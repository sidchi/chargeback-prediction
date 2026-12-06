# Online features

Up to v1.0 the service scored a **feature vector**: the caller had to know each customer's
attempts in the last hour, declines in the last 30 days, account-updater reissues in the last
90 days and so on. At authorization time nobody has that table. What the payment flow has is
the charge itself and a stream of events.

Roadmap item 14 closes that gap. The service now keeps per-customer state, updated one event at
a time, and computes the same 30 features for a raw authorization. A parity check proves the
online numbers are the batch numbers: replay the dataset event by event, score every approved
charge before recording it, and compare all 30 features with the batch row.

```bash
uv run cbp features --check-online      # build the table, then replay and compare
```

```
online vs. batch features
rows compared      36828  (30 features each)
mismatches             0
missing rows           0
largest diff     2.8e-14  (approved_usd_24h)
PARITY OK
```

It exits 1 on any mismatch, so it can gate a deploy. The same check runs in the test suite on
three seeds and on a mid-history snapshot.

## Where skew comes from, and how it is designed out

Training/serving skew rarely comes from the model. It comes from two implementations of the
same feature that disagree on an edge case: a window boundary, events at the same timestamp, a
timezone, which source counts as a "card update". The design keeps the surface for that small:

1. **One formula, two engines.** `features/vector.py::feature_vector` is the only code that
   turns history into features. The batch pipeline and the online store each answer the same
   questions (how many attempts in `[t - 1h, t)`? last dispute before `t`?) and pass the answers
   in as a `HistorySnapshot`. Window lengths are constants both engines import.
2. **The parity test checks the remainder.** Everything that can still differ is the history
   bookkeeping, and `check_parity` compares it on tens of thousands of real (synthetic) charges.
   Counts, flags and timestamps match exactly. Dollar sums match to about 1e-14: the batch
   engine sums float dollars through prefix sums, the online store sums integer cents.
3. **End to end through HTTP.** `tests/test_online_service.py` replays history up to real
   charges of each kind (initial, renewal, one-off, retry), posts the raw authorization, and
   checks the response's features against the batch row and its probability against `/v1/score`
   for that row.

The batch refactor that introduced `feature_vector` left `cbp features` output byte-identical.

## The online store

`features/online.py::OnlineFeatureStore`, per customer:

| State | Used for | Size |
|---|---|---|
| Deque of attempt times, 7-day horizon | `attempts_1h/24h/7d` | attempts in the last 7 days |
| Deque of decline times, 30-day horizon | `declines_24h/30d` | declines in the last 30 days |
| Deque of approved amounts (cents), 1-day horizon | `approved_usd_24h` | approvals in the last day |
| Deques of updater / customer card updates, 90-day horizon | `au_updates_90d`, `customer_card_updates_90d` | updates in the last 90 days |
| Tallies (total, latest time, count at latest, previous time) | prior disputes, renewals, subscription declines, every "days since" | O(1) |
| Static profile | account age, email type, billing/BIN countries | O(1) |

Windows evict on write, relative to the newest event, so memory follows recent activity, not
account lifetime. On the default dataset (5,000 customers, 51k events) the store holds about
13k window entries after a full replay.

**Same-instant events.** A charge at `t` sees `[t - window, t)`, exactly like the batch
pipeline. Two attempts at the same second, or a card update logged at the charge's own
timestamp, are recorded but not counted. Tallies remember how many events share their latest
timestamp, and the distinct timestamp before it, so "count before `t`" and "last event before
`t`" stay O(1).

**Ordering contract.** Events for a customer must arrive in time order, and an authorization
must be no older than the customer's latest event. Anything older raises
`OutOfOrderEventError` (HTTP 409) instead of silently corrupting a window. That is the main
simplification here: a stream processor in production would hold a watermark with allowed
lateness, or keep event-time state in something like Flink's RocksDB backend, and would be
tested against this store with the same parity harness.

**What the store never sees.** `CustomerRecord` has no `persona`: the synthetic ground-truth
label can't reach serving even by accident. Dispute events carry a reason code, and the store
keeps only its category and filing time.

**Thread safety.** FastAPI runs sync endpoints on a thread pool, and a deque must not be
mutated while another thread iterates it. Every public method takes one lock. Contention is
not a concern at this scale (computing features takes microseconds); a sharded store keyed by
customer would remove it.

**Speed.** Replaying 51k events takes about 0.4 s including the sort (about 280k events/s), and
computing one authorization's features takes about 14 µs at p50 and 34 µs at p99 in the CI
container. That is noise next to model inference.

## HTTP API

Start the service with an event source to replay at startup:

```bash
uv run cbp serve --events data/synthetic          # or CBP_EVENTS=data/synthetic
```

Without one, both endpoints below return 503 and `/v1/score` works as before.

### `POST /v1/score/authorization`

```json
{
  "transaction_id": "txn_live_0001",
  "customer_id": "cus_000123",
  "subscription_id": "sub_000456",
  "created_at": "2027-01-20T09:15:00Z",
  "kind": "renewal",
  "amount_cents": 1299,
  "network": "visa",
  "bin_country": "US",
  "ip_country": null,
  "attempt": 1
}
```

The response has the champion's probability and relative risk plus the 30 computed `features`,
so an audit log can show exactly what the model saw. A shadow challenger scores it too, as on
`/v1/score`. **Scoring records nothing**: the outcome isn't known yet. Post it afterwards as an
`attempt` event.

Errors: 404 for an unknown customer or subscription (or a subscription that belongs to someone
else), 409 for an authorization older than the customer's latest event, 422 for schema
violations such as a renewal without a `subscription_id` or a timestamp without a UTC offset.

### `POST /v1/events`

One event per request, tagged by `type`:

| `type` | Fields | Effect |
|---|---|---|
| `customer_created` | `customer_id`, `created_at`, `country`, `email_domain_type`, `bin_country` | starts tracking the customer |
| `subscription_started` | `subscription_id`, `customer_id`, `plan`, `started_at` | subscription age, plan |
| `cancel_requested` | `subscription_id`, `at` | `charged_after_cancel_request` for later charges |
| `attempt` | `authorization` (as above), `approved` | velocity, declines, approved dollars, renewals |
| `card_updated` | `customer_id`, `at`, `source` (`account_updater` or `customer`) | card-on-file features |
| `dispute_filed` | `customer_id`, `filed_at`, `reason_code` (e.g. `visa:10.4`) | prior-dispute features, by filing date |

Duplicate sign-ups or subscription starts and late events get 409; unknown entities 404.
`GET /v1/model` reports the store's customers, subscriptions, events applied, buffered window
entries and latest event time.

## Trade-offs worth discussing

- **Stateful service.** Up to now the service was stateless and scaled horizontally by adding
  replicas. With an in-process store, every replica needs every event for the customers it
  scores. The production shape keeps the scoring service stateless and moves this store behind
  an interface: Redis or a key-value store fed by a stream processor, with `/v1/events` replaced
  by a consumer on the payments event bus. The store is the reference implementation that
  backend would be parity-tested against.
- **Replay on startup vs. snapshots.** Replaying the event log at startup is simple and correct,
  and fast enough for this dataset. At real volume you would checkpoint the state and replay
  only the tail.
- **Reject late events vs. accept them.** Rejecting keeps every window exact and makes delivery
  problems visible. Accepting with allowed lateness keeps more data but means a score can
  change after the fact. For a fraud score taken at authorization, the score you served is the
  one that matters, so this store rejects and the caller decides what to do.
- **One event per request.** It keeps error handling unambiguous (which event failed, what was
  applied). A batch endpoint with per-event results would cut round trips for backfills.
