"""The plain baseline: Raft's safety properties, checked on the trace."""

from .data import APP_RESP, NODES

LEADER = 2


def violations(ticks, sent=False, late=0) -> list[tuple[int, str, int]]:
    """Return (tick, rule, node) for every broken property.

    sent adds one rule that reads the replies as they were sent. A reply is sent
    at the end of a tick, the moment the node's log is read, so the rule is
    exact. late gives the node that many ticks to catch up before the check, as
    if the log were read later than the reply was sent. A reply the run ends
    before checking is not checked."""
    found = []
    prev = None
    leaders = {}  # term -> node
    committed = {}  # index -> (term, checksum)
    committed_at = {}  # index -> term of the first node that reported it committed
    max_last = [0] * NODES
    reported_commit = 0
    held = {}  # (node, term) -> longest log seen while the node was in that term
    waiting = []  # sent replies not checked yet: (tick to check at, message)
    for t, tick in enumerate(ticks):
        state = tick["n"]
        # Log length of each receiver just before its first delivery this tick.
        before = {}
        for m in tick["m"]:
            before.setdefault(m[2], m[10])
        for i, (role, term, vote, commit, last, _up, restarted) in enumerate(state):
            node = i + 1
            max_last[i] = max(max_last[i], last)
            if role == LEADER:
                if leaders.setdefault(term, node) != node:
                    found.append((t, "two_leaders_in_one_term", node))
                new = prev is None or prev[i][0] != LEADER or prev[i][1] != term
                # Raft promises a leader only what earlier terms committed. It
                # has already added its own empty entry here.
                if new and last - 1 < max((i for i, at in committed_at.items() if at < term), default=0):
                    found.append((t, "leader_missing_committed_entries", node))
            if prev is None:
                continue
            p_role, p_term, p_vote, p_commit, p_last = prev[i][:5]
            if term < p_term:
                found.append((t, "term_went_back", node))
            if term == p_term and p_vote and vote != p_vote:
                found.append((t, "vote_changed_in_term", node))
            if commit < p_commit and not restarted:
                found.append((t, "commit_went_back", node))
            if restarted and before.get(node, last) < p_last:
                found.append((t, "log_shorter_after_restart", node))
            if role == LEADER and p_role == LEADER and term == p_term and last < p_last:
                found.append((t, "leader_log_shrank", node))
        # A log can grow and be cut back within one tick, so count the length
        # seen before each delivery as well as at the end of the tick. Within one
        # term a Raft follower's log does not shrink, so bound acks by term.
        def saw(i, term, length):
            max_last[i] = max(max_last[i], length)
            held[i, term] = max(held.get((i, term), 0), length)

        for i, s in enumerate(state):
            saw(i, s[1], s[4])
        for m in tick["m"]:
            i = m[2] - 1
            saw(i, state[i][1], m[10])
            if prev is not None:
                saw(i, prev[i][1], m[10])
        for m in tick["m"]:
            typ, src, term, match, reject = m[0], m[1], m[3], m[7], m[8]
            if typ == APP_RESP and not reject and match > held.get((src - 1, term), max_last[src - 1]):
                found.append((t, "acked_entries_it_never_had", src))
        # A committed index must be within the log of a majority. This compares
        # lengths only: it cannot see which entries those logs hold.
        high = max(s[3] for s in state)
        if high > reported_commit and sum(s[4] >= high for s in state) <= NODES // 2:
            reported_commit = high
            node = 1 + max(range(NODES), key=lambda i: state[i][3])
            found.append((t, "committed_without_a_majority", node))
        if sent:
            waiting += [(t + late, m) for m in tick["s"] if m[0] == APP_RESP and not m[8]]
        while waiting and waiting[0][0] <= t:
            m = waiting.pop(0)[1]
            src, term, match = m[1], m[3], m[7]
            bound = held.get((src - 1, term), max_last[src - 1])
            if state[src - 1][1] != term:
                # It moved to a later term since.
                bound = max(bound, state[src - 1][4])
            if match > bound:
                found.append((t, "sent_ack_beyond_log", src))
        for node, index, term, checksum in tick["c"]:
            committed_at.setdefault(index, state[node - 1][1])
            if committed.setdefault(index, (term, checksum)) != (term, checksum):
                found.append((t, "committed_entries_disagree", node))
        prev = state
    return found
