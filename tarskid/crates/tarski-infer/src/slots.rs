use std::collections::{BTreeMap, VecDeque};

use tarski_proto::{PriorityClass, TenantId};

#[derive(Debug, Clone)]
struct SlotEntry {
    slot_id: u32,
    last_tenant: Option<TenantId>,
    busy: bool,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct SlotAllocation {
    pub slot_id: u32,
    /// True whenever the slot previously held a DIFFERENT tenant's KV cache and MUST be erased
    /// before sending the new prompt (RFC-0001 §6.1 cross-tenant isolation invariant).
    pub requires_kv_erase: bool,
}

/// Multi-tenant continuous-batching KV cache slot allocator enforcing strict intra-tenant
/// prefix reuse and mandatory KV slot erasure on cross-tenant handoff.
#[derive(Debug)]
pub struct SlotTable {
    slots: Vec<SlotEntry>,
    pub kv_erases_performed: u64,
}

impl SlotTable {
    pub fn new(num_slots: u32) -> Self {
        let count = num_slots.max(1);
        let slots = (0..count)
            .map(|id| SlotEntry {
                slot_id: id,
                last_tenant: None,
                busy: false,
            })
            .collect();
        Self {
            slots,
            kv_erases_performed: 0,
        }
    }

    pub fn active_count(&self) -> u32 {
        self.slots.iter().filter(|s| s.busy).count() as u32
    }

    /// Acquire a free slot for `tenant_id`, preferring same-tenant warm slots first, then
    /// untouched slots, then another tenant's idle slot (flagged with `requires_kv_erase = true`).
    pub fn try_acquire(&mut self, tenant_id: TenantId) -> Option<SlotAllocation> {
        // 1. Warm same-tenant slot (intra-tenant prefix caching preserved).
        if let Some(slot) = self
            .slots
            .iter_mut()
            .find(|s| !s.busy && s.last_tenant == Some(tenant_id))
        {
            slot.busy = true;
            return Some(SlotAllocation {
                slot_id: slot.slot_id,
                requires_kv_erase: false,
            });
        }
        // 2. Clean untouched slot.
        if let Some(slot) = self
            .slots
            .iter_mut()
            .find(|s| !s.busy && s.last_tenant.is_none())
        {
            slot.busy = true;
            slot.last_tenant = Some(tenant_id);
            return Some(SlotAllocation {
                slot_id: slot.slot_id,
                requires_kv_erase: false,
            });
        }
        // 3. Reclaim another tenant's idle slot -> MUST erase KV cache first!
        if let Some(slot) = self.slots.iter_mut().find(|s| !s.busy) {
            let needs_erase = slot.last_tenant.is_some_and(|prev| prev != tenant_id);
            slot.busy = true;
            slot.last_tenant = Some(tenant_id);
            if needs_erase {
                self.kv_erases_performed += 1;
            }
            return Some(SlotAllocation {
                slot_id: slot.slot_id,
                requires_kv_erase: needs_erase,
            });
        }
        None
    }

    pub fn release(&mut self, slot_id: u32) {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.slot_id == slot_id) {
            slot.busy = false;
        }
    }
}

/// Priority + Weighted Deficit Round-Robin (DRR) fair-share queue across tenants.
#[derive(Debug, Default)]
pub struct FairShareQueue<T> {
    queues: BTreeMap<(PriorityClass, TenantId), VecDeque<T>>,
    deficits: BTreeMap<TenantId, i64>,
    weights: BTreeMap<TenantId, u32>,
}

impl<T> FairShareQueue<T> {
    pub fn set_weight(&mut self, tenant_id: TenantId, weight: u32) {
        self.weights.insert(tenant_id, weight.max(1));
    }

    pub fn enqueue(&mut self, priority: PriorityClass, tenant_id: TenantId, item: T) {
        self.queues
            .entry((priority, tenant_id))
            .or_default()
            .push_back(item);
        self.deficits.entry(tenant_id).or_insert(0);
    }

    pub fn len(&self) -> usize {
        self.queues.values().map(VecDeque::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Pop the next highest-priority item using weighted DRR among active tenants at that priority.
    pub fn dequeue(&mut self) -> Option<(PriorityClass, TenantId, T)> {
        for priority in [
            PriorityClass::P0Interactive,
            PriorityClass::P1ForegroundAgent,
            PriorityClass::P2SwarmBatch,
            PriorityClass::P3Background,
        ] {
            let active_tenants: Vec<TenantId> = self
                .queues
                .iter()
                .filter(|((p, _), q)| *p == priority && !q.is_empty())
                .map(|((_, tid), _)| *tid)
                .collect();
            if active_tenants.is_empty() {
                continue;
            }
            // Credit each active tenant its weight quantum, then serve the tenant with largest deficit.
            let mut best_tid = active_tenants[0];
            let mut best_score = i64::MIN;
            for tid in &active_tenants {
                let w = *self.weights.get(tid).unwrap_or(&10) as i64;
                let entry = self.deficits.entry(*tid).or_insert(0);
                *entry += w;
                if *entry > best_score {
                    best_score = *entry;
                    best_tid = *tid;
                }
            }
            let item = self
                .queues
                .get_mut(&(priority, best_tid))
                .and_then(VecDeque::pop_front)?;
            if let Some(d) = self.deficits.get_mut(&best_tid) {
                *d -= 10;
            }
            return Some((priority, best_tid, item));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_table_preserves_intra_tenant_prefix_and_erases_on_cross_tenant_switch() {
        let t1 = TenantId::new();
        let t2 = TenantId::new();
        let mut table = SlotTable::new(1);

        let a1 = table.try_acquire(t1).unwrap();
        assert!(!a1.requires_kv_erase);
        assert!(table.try_acquire(t2).is_none()); // single slot busy
        table.release(a1.slot_id);

        // Same tenant reuses warm KV cache (no erase).
        let a2 = table.try_acquire(t1).unwrap();
        assert!(!a2.requires_kv_erase);
        table.release(a2.slot_id);

        // Different tenant MUST trigger KV erase!
        let a3 = table.try_acquire(t2).unwrap();
        assert!(a3.requires_kv_erase);
        assert_eq!(table.kv_erases_performed, 1);
    }

    #[test]
    fn fair_share_queue_prioritizes_interactive_and_balances_tenants() {
        let t_a = TenantId::new();
        let t_b = TenantId::new();
        let mut q = FairShareQueue::default();
        q.set_weight(t_a, 10);
        q.set_weight(t_b, 10);

        for i in 0..4 {
            q.enqueue(PriorityClass::P2SwarmBatch, t_a, format!("a-{i}"));
        }
        q.enqueue(PriorityClass::P2SwarmBatch, t_b, "b-0".into());
        q.enqueue(PriorityClass::P0Interactive, t_b, "interactive".into());

        // P0Interactive jumps ahead of P2SwarmBatch immediately.
        let (p0, _, first) = q.dequeue().unwrap();
        assert_eq!(p0, PriorityClass::P0Interactive);
        assert_eq!(first, "interactive");

        // Next two P2 dequeues alternate fairly between t_a and t_b instead of starving t_b.
        let (_, tid1, _) = q.dequeue().unwrap();
        let (_, tid2, _) = q.dequeue().unwrap();
        assert_ne!(tid1, tid2);
    }
}
