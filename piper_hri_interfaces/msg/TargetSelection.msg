# Internal retained selection event used to reset perception and target snapshots.
# Event timestamp used to order selections across perception mode manager restarts.
builtin_interfaces/Time stamp
# Monotonic identifier within a single perception mode manager lifetime.
uint32 selection_id
# Selected target class (e.g. "chair" or "bag_handle").
string target_kind
