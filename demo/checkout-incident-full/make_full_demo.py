"""Build checkout-incident-full.json: the original checkout demo (metrics kept byte-for-byte
identical, so the T1/T2 results stay the same) plus traces/spans, logs and change events
that tell one consistent story around a payment-db fault at t = 0."""
import json, random, sys, uuid

SRC, OUT = sys.argv[1], sys.argv[2]
rng = random.Random(20261210)
src = json.load(open(SRC))
T0, T_END = -180.0, 58.0          # window the pipeline reads (base -180..-60, frames -60..60)

def tid(): return uuid.UUID(int=rng.getrandbits(128)).hex
def sid(): return '%016x' % rng.getrandbits(64)

spans, logs, events = [], [], []

def fault_level(svc, t):
    """0 = healthy. Rises before t=0 on payment-db only (precursors), then cascades after 0."""
    onset = {'payment-db': 0, 'payment-service': 8, 'checkout-service': 18,
             'api-gateway': 30, 'frontend': 38}
    if svc == 'payment-db' and -50 <= t < 0:
        return 0.15 + 0.35 * (t + 50) / 50          # slow-query precursor
    if svc in onset and t >= onset[svc]:
        return 1.0
    return 0.0

BASE = {'frontend': 9, 'api-gateway': 4, 'auth-service': 6, 'auth-db': 3, 'catalog-service': 7,
        'catalog-db': 5, 'cache-redis': 0.8, 'cart-service': 5, 'checkout-service': 12,
        'inventory-service': 6, 'inventory-db': 4, 'payment-service': 10, 'payment-db': 6,
        'order-service': 8, 'order-db': 4, 'message-broker': 1.5, 'notification-worker': 15,
        'shipping-worker': 12, 'shipping-service': 9}
OPS = {('frontend', 'api-gateway'): 'HTTP', ('api-gateway', 'auth-service'): 'gRPC',
       ('api-gateway', 'catalog-service'): 'gRPC', ('api-gateway', 'cart-service'): 'gRPC',
       ('api-gateway', 'checkout-service'): 'gRPC'}

def span(trace, parent, svc, op, t, dur, err=False, code=None, peer=None):
    s = dict(trace_id=trace, span_id=sid(), parent_span_id=parent, service=svc, operation=op,
             time=round(t, 3), duration_ms=round(dur, 2), status='ERROR' if err else 'OK')
    if code is not None: s['status_code'] = code
    if peer: s['peer_service'] = peer
    spans.append(s)
    return s['span_id']

def d(svc, t, mult=1.0):
    lvl = fault_level(svc, t)
    base = BASE.get(svc, 5) * rng.lognormvariate(0, 0.25) * mult
    if svc == 'payment-db':
        return base * (1 + 6 * lvl) if lvl < 1 else base * rng.uniform(40, 70)
    return base * (1 + 8 * lvl)

def call(trace, parent, path, t, route):
    """path: list of services, each calls the next. Returns (total_ms, error)."""
    svc = path[0]
    own = d(svc, t)
    child_ms, err = 0.0, False
    sp = sid()
    if len(path) > 1:
        c_ms, err = call(trace, sp, path[1:], t + own / 2000, route)
        child_ms = c_ms
        if svc == 'order-service' and not err:
            b_ms, _ = call(trace, sp, ['message-broker'], t + (own / 2 + c_ms) / 1000, route)
            child_ms += b_ms
    if svc == 'payment-db' and fault_level(svc, t) >= 1 and rng.random() < 0.7:
        err = True
    if svc == 'payment-db' and -8 <= t < 0 and rng.random() < 0.4:
        err = True
    total = own + child_ms
    code = (500 if err else 200) if svc in ('frontend', 'api-gateway') else None
    if svc == 'api-gateway' and err and t > 30: code = 504
    op = route if svc in ('frontend', 'api-gateway') else {
        'payment-db': 'SELECT/UPDATE payments', 'order-db': 'INSERT orders', 'auth-db': 'SELECT users',
        'catalog-db': 'SELECT products', 'inventory-db': 'UPDATE stock', 'cache-redis': 'GET/SET',
        'message-broker': 'publish order.created', 'cart-service': 'GetCart', 'inventory-service': 'ReserveStock', 'payment-service': 'Charge', 'order-service': 'CreateOrder', 'shipping-service': 'CreateLabel', 'catalog-service': 'ListProducts', 'auth-service': 'Login'}.get(svc, f'{svc}.handle')
    spans.append(dict(trace_id=trace, span_id=sp, parent_span_id=parent, service=svc, operation=op,
                      time=round(t, 3), duration_ms=round(total, 2), status='ERROR' if err else 'OK',
                      **({'status_code': code} if code else {})))
    return total, err

def call_tree(trace, parent, svc, subs, t, route):
    """svc calls each sub-path in turn (sequential fan-out); stops at the first failure."""
    sp = sid(); own = d(svc, t); cur = t + own / 2000; child = 0.0; err = False
    for path in subs:
        if not path: continue
        ms, e = call(trace, sp, path, cur, route)
        cur += ms / 1000; child += ms; err = err or e
        if e: break
    total = own + child
    spans.append(dict(trace_id=trace, span_id=sp, parent_span_id=parent, service=svc,
                      operation=f'{svc}.{route.split()[1].strip("/")}', time=round(t, 3),
                      duration_ms=round(total, 2), status='ERROR' if err else 'OK'))
    return total, err

ROUTES = [  # (rate per second, route name, list of call chains below api-gateway)
    (0.8, 'POST /checkout', [['checkout-service', 'cart-service', 'cache-redis'],
                              ['checkout-service', 'inventory-service', 'inventory-db'],
                              ['checkout-service', 'payment-service', 'payment-db'],
                              ['checkout-service', 'order-service', 'order-db']]),
    (0.9, 'GET /products', [['catalog-service', 'cache-redis'], ['catalog-service', 'catalog-db']]),
    (0.30, 'POST /login', [['auth-service', 'auth-db']]),
    (0.55, 'POST /cart', [['cart-service', 'cache-redis']]),
]

USERS = ['u%04d' % i for i in range(1, 400)]
t = T0
next_t = {r[1]: T0 + rng.expovariate(r[0]) for r in ROUTES}
while True:
    route = min(next_t, key=next_t.get)
    t = next_t[route]
    if t >= T_END: break
    rate, _, chains = next(r for r in ROUTES if r[1] == route)
    next_t[route] = t + rng.expovariate(rate)
    tr = tid()
    fe, gw = sid(), sid()
    entry = chains[0][0]
    subs = [c[1:] for c in chains]
    if route == 'GET /products' and rng.random() < 0.75:
        subs = [c for c in subs if c[-1] != 'catalog-db']   # cache hit, DB not touched
    total, err = call_tree(tr, gw, entry, subs, t + 0.004, route)
    cur = t + total / 1000
    gw_ms = total + d('api-gateway', t); fe_ms = gw_ms + d('frontend', t)
    if route == 'POST /checkout' and t >= 30 and rng.random() < 0.5:
        err = True; gw_ms = max(gw_ms, 3000.0)         # gateway timeouts after cascade
    code = (504 if t > 30 else 500) if err else 200
    spans.append(dict(trace_id=tr, span_id=gw, parent_span_id=fe, service='api-gateway', operation=route,
                      time=round(t + 0.002, 3), duration_ms=round(gw_ms, 2), status='ERROR' if err else 'OK',
                      status_code=code))
    spans.append(dict(trace_id=tr, span_id=fe, parent_span_id=None, service='frontend', operation=route,
                      time=round(t, 3), duration_ms=round(fe_ms, 2), status='ERROR' if err else 'OK',
                      status_code=code))
    user = rng.choice(USERS)
    logs.append(dict(time=round(t + fe_ms / 1000, 3), service='api-gateway',
                     level='ERROR' if err else 'INFO', trace_id=tr,
                     message=f'{route} {code} {gw_ms:.0f}ms user={user}'))
    if err:
        logs.append(dict(time=round(t + fe_ms / 1000 + 0.01, 3), service='frontend', level='ERROR', trace_id=tr,
                         message=f'Checkout failed for user={user}: upstream returned {code}'))
    if route == 'POST /checkout' and not err:
        oid = 'ORD-%06d' % rng.randrange(10**6)
        logs.append(dict(time=round(cur, 3), service='order-service', level='INFO', trace_id=tr,
                         message=f'Order {oid} created, total={rng.randrange(80, 2400)}.000 VND x1000'))
        logs.append(dict(time=round(cur + 0.01, 3), service='message-broker', level='DEBUG', trace_id=tr,
                         message=f'Published order.created {oid} to topic orders (partition {rng.randrange(6)})'))
        logs.append(dict(time=round(cur + 0.02, 3), service='payment-service', level='INFO', trace_id=tr,
                         message=f'Payment captured for {oid} via gateway=napas'))
    if route == 'POST /checkout':
        n_items = rng.randint(1, 5)
        logs.append(dict(time=round(t + 0.006, 3), service='checkout-service', level='INFO', trace_id=tr,
                         message=f'Checkout started user={user} items={n_items}'))
        logs.append(dict(time=round(t + 0.009, 3), service='cart-service', level='INFO', trace_id=tr,
                         message=f'Loaded cart for user={user} ({n_items} items) from cache-redis'))
        logs.append(dict(time=round(t + 0.02, 3), service='inventory-service', level='INFO', trace_id=tr,
                         message=f'Reserved {n_items} items, reservation=RSV-{rng.randrange(10**6):06d}'))
        logs.append(dict(time=round(t + 0.03, 3), service='payment-service', level='DEBUG', trace_id=tr,
                         message=f'Charging user={user} via napas, idempotency_key={sid()[:12]}'))
    if route == 'GET /products':
        logs.append(dict(time=round(t + 0.01, 3), service='catalog-service', level='INFO', trace_id=tr,
                         message=f'Served products page={rng.randrange(1, 40)} category={rng.choice(["phone","laptop","audio","watch","camera"])}'))
    if route == 'POST /cart':
        logs.append(dict(time=round(t + 0.01, 3), service='cart-service', level='INFO', trace_id=tr,
                         message=f'Added SKU-{rng.randrange(10000, 99999)} x{rng.randint(1,3)} to cart user={user}'))
    if route == 'POST /login' and not err:
        logs.append(dict(time=round(t + 0.04, 3), service='auth-service', level='INFO', trace_id=tr,
                         message=f'Login ok user={user}, token ttl=3600s'))
    if route == 'POST /login' and rng.random() < 0.08:
        logs.append(dict(time=round(t + 0.05, 3), service='auth-service', level='WARN', trace_id=tr,
                         message=f'Invalid password for user={user} (attempt {rng.randint(1,3)})'))
    if route == 'GET /products' and rng.random() < 0.05:
        logs.append(dict(time=round(t + 0.03, 3), service='catalog-service', level='DEBUG', trace_id=tr,
                         message='Cache miss for products:page:%d, loaded from catalog-db' % rng.randrange(1, 40)))

# background async consumers
x = T0
while x < T_END:
    x += rng.expovariate(0.35)
    tr = tid(); w = rng.choice(['notification-worker', 'shipping-worker'])
    root = sid()
    if w == 'shipping-worker':
        ms, _ = call(tr, root, ['shipping-service'], x + 0.003, 'shipping')
    else:
        ms = 0.0
    ms_b, _ = call(tr, root, ['message-broker'], x + 0.001, 'consume')
    spans.append(dict(trace_id=tr, span_id=root, parent_span_id=None, service=w,
                      operation='consume order.created', time=round(x, 3),
                      duration_ms=round(ms + ms_b + d(w, x), 2), status='OK'))
    logs.append(dict(time=round(x + 0.02, 3), service=w, level='INFO', trace_id=tr,
                     message='Sent order confirmation e-mail' if w == 'notification-worker'
                     else 'Shipment label requested from carrier=ghn'))

# periodic housekeeping noise for every service
services = sorted({m['service'] for m in src['metrics']})
for s in services:
    k = T0 + rng.uniform(0, 15)
    while k < T_END:
        logs.append(dict(time=round(k, 3), service=s, level='DEBUG', message='GET /healthz 200 1ms'))
        k += 15
    k = T0 + rng.uniform(0, 30)
    if s.endswith('-service'):
        while k < T_END:
            logs.append(dict(time=round(k, 3), service=s, level='DEBUG',
                             message=f'GC pause {rng.uniform(3, 18):.1f}ms (G1 Young Generation)'))
            k += rng.uniform(20, 40)

def ev(time, service, level, message, kind=None, **extra):
    logs.append(dict(time=time, service=service, level=level, message=message))
    if kind:
        events.append(dict(time=time, service=service, type=kind, message=message, **extra))

# ---- the story (precursors before t_c = 0, cascade after) ----
ev(-160.0, 'shipping-worker', 'INFO', 'Cron: reconciling 42 pending shipments', 'cron')
ev(-140.5, 'notification-worker', 'WARN', 'SMTP provider rate-limited (429), backing off 5s', 'noise')
ev(-118.2, 'catalog-service', 'INFO', 'Deployment rollout catalog-service v3.2.1 started (2/2 replicas)', 'deploy',
   version='v3.2.1')
ev(-104.9, 'catalog-service', 'INFO', 'Deployment rollout catalog-service v3.2.1 complete, readiness OK', 'deploy',
   version='v3.2.1')
ev(-96.0, 'payment-db', 'INFO',
   'Config reload applied by ops-bot: innodb_buffer_pool_size 2048M -> 256M, max_connections 300 -> 60',
   'config_change', change_id='CHG-7731')
ev(-95.4, 'payment-db', 'INFO', 'Buffer pool resized; evicting 1.79 GB of cached pages', None)
ev(-71.3, 'cache-redis', 'WARN', 'maxmemory reached, evicted 1200 keys (allkeys-lru)', 'noise')
ev(-58.0, 'inventory-service', 'WARN', 'Stock for SKU-88121 below threshold (3 left)', 'noise')
qid = 0
for tt in [-48.2, -41.7, -36.0, -30.9, -26.4, -22.0, -18.3, -15.1, -12.2, -9.6, -7.4, -5.5, -3.9, -2.4, -1.1]:
    qid += 1
    ms = int(400 + (tt + 50) * 60 + rng.uniform(0, 300))
    ev(tt, 'payment-db', 'WARN',
       f'Slow query {ms}ms rows_examined={rng.randrange(80000, 400000)}: UPDATE payments SET status=? WHERE order_id=?',
       None)
for tt in [-24.6, -16.9, -11.0, -6.3, -3.0, -0.8]:
    ev(tt, 'payment-db', 'WARN', f'Connections in use {rng.randrange(52, 60)}/60, {rng.randrange(3, 20)} clients waiting', None)
for tt in [-19.8, -13.4, -8.9, -4.7, -2.2, -0.6]:
    ev(tt, 'payment-service', 'WARN', f'payment-db call exceeded 800ms, retry {rng.randint(1, 2)}/3', None)
ev(-60.0, 'payment-service', 'INFO', 'HikariPool-1 stats (total=20, active=4, idle=16, waiting=0)', None)
ev(-30.0, 'payment-service', 'INFO', 'HikariPool-1 stats (total=20, active=17, idle=3, waiting=2)', None)
ev(-5.0, 'payment-db', 'ERROR', 'Lock wait timeout exceeded; try restarting transaction (order_id=ORD-551204)', None)
ev(-1.9, 'payment-db', 'ERROR', 'Too many connections (60/60), rejecting new client from payment-service', None)
ev(-1.2, 'payment-service', 'ERROR', 'HikariPool-1 - Connection is not available, request timed out after 3000ms', None)
# after the cutoff: hidden by the Workbench (evidence must be before t_c), kept for completeness
ev(2.0, 'payment-db', 'ERROR', 'InnoDB: page read stall, disk wait 112ms', None)
ev(9.0, 'payment-service', 'ERROR', 'Circuit breaker OPEN for payment-db after 50% failures', None)
ev(19.0, 'checkout-service', 'ERROR', 'Payment step failed: UNAVAILABLE from payment-service', None)
ev(31.0, 'api-gateway', 'ERROR', 'Upstream checkout-service timeout (3000ms), returned 504', None)
ev(40.0, 'frontend', 'ERROR', 'ALERT fired: checkout error rate 22% > 5% for 30s (page on-call)', 'alert',
   severity='critical')

# denser dependency observations (every ~15 s before t_c); same 21 edges as the original
edges = sorted({(e['caller'], e['callee'], e['protocol']) for e in src['dependencies']})
deps = list(src['dependencies'])
for a, b, p in edges:
    k = T0 + rng.uniform(0, 15)
    while k < 0:
        deps.append(dict(caller=a, callee=b, time=round(k, 1), protocol=p)); k += 15
deps.sort(key=lambda e: (e['time'], e['caller'], e['callee']))

# sanity: every span service->peer pair must be a known edge (or same service)
known = {(a, b) for a, b, _ in edges}
by_id = {s['span_id']: s for s in spans}
bad = {(by_id[s['parent_span_id']]['service'], s['service']) for s in spans
       if s['parent_span_id'] in by_id and by_id[s['parent_span_id']]['service'] != s['service']} - known
assert not bad, bad

spans.sort(key=lambda s: s['time']); logs.sort(key=lambda r: r['time']); events.sort(key=lambda r: r['time'])
doc = dict(case='demo-checkout-full', observation_start=src['observation_start'],
           manifest=dict(description='Mô phỏng sự cố thanh toán: payment-db bị đổi cấu hình lúc -96 s, '
                                     'lỗi bùng lúc 0 s và lan payment-service → checkout-service → api-gateway → frontend.',
                         synthetic=True, root_cause='payment-db', fault_onset_s=0,
                         note='Metric giữ nguyên từ checkout-incident.json; spans, logs, events là mô phỏng.'),
           metrics=src['metrics'], dependencies=deps, spans=spans, logs=logs, events=events)
open(OUT, 'w').write(json.dumps(doc, ensure_ascii=False, separators=(',', ':')))
pre = lambda rows: sum(r['time'] < 0 for r in rows)
print('spans', len(spans), 'pre', pre(spans), '| logs', len(logs), 'pre', pre(logs),
      '| events', len(events), '| deps', len(deps), '| traces', len({s['trace_id'] for s in spans}))
import os; print('bytes', os.path.getsize(OUT), 'MiB', round(os.path.getsize(OUT) / 2**20, 2))
