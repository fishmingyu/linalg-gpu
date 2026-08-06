# Demo data contract

The browser demo keeps three layers visibly separate:

- **Learn** generates classical tiled Cholesky/QR task graphs and an Eigh phase map;
- **Implementation** maps the selected concept to the frozen production artifact and its fused/shape-specific routes;
- **Evidence** loads checked-in raw benchmark rows or an explicitly imported profiler trace.

Generated schedules use **model units**, never microseconds. A measured trace
must set `source: "profiler"` and include the artifact SHA-256, environment ID,
case metadata and real microsecond timestamps. The importer rejects measured
traces without that provenance.

The production artifacts contain fused megakernels, specialized dispatch and,
for some QR routes, graph replay. Therefore the four-color tile view explains
the algorithm's dependency grammar; it does not pretend every tile task is a
physical kernel launch. Imported profiler data switches the timeline to
measured microseconds, while tile/DAG views appear only when instrumentation
also supplies tile coordinates and dependencies.

Eigh uses a three-phase stacked view. Its default equal widths encode ordering
only. Actual widths are shown only when an imported profiler trace supplies
`phases[].duration_us`.

Serve from the repository root so the page can load checked-in results:

```sh
make serve
```

Open <http://localhost:8000/demo/>. The import format is defined by
[`trace-schema.json`](trace-schema.json).
