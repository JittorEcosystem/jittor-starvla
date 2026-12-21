# Benchmarking

[中文](benchmarks.md) · [Documentation](index.en.md)

Prepare both backends and one shared set of LIBERO weights using the [examples](upstream-guide.en.md). Fix the GPU, images, instruction and precision. Record the driver, source revisions and checkpoint. This page describes the procedure. No timing results have been published for this adapter release.

## One-shot action prediction

Use Linux with GNU time and an empty output directory. Each process predicts one 8 × 7 action chunk.

```bash
mkdir -p outputs
for backend in pytorch jittor; do
  for i in 1 2 3 4 5; do
    /usr/bin/time -f '%e' -o "outputs/$backend-$i.time" \
      python run.py predict --backend "$backend" > "outputs/$backend-$i.json"
  done
done
```

Each `.time` file records wall time in seconds from process launch through JSON output, including model loading. Report the first run separately because Jittor may compile kernels. Report the median and range of the remaining four runs. Retain the action files to check for finite values and matching shapes. Use a fresh directory for each experiment.

## Persistent serving and simulation

| Metric | Measurement |
|---|---|
| Latency | Warm up the [policy server](upstream-guide.en.md), send a fixed observation and time the full reply at the client. Report request count, concurrency, median and P95. |
| Throughput | Divide completed action chunks by elapsed request time. Include chunk length and the number of actions executed. |
| Simulation success | Match tasks, initial states, seeds and step limits. Count successes per backend, shared successes, timeouts and runtime errors. |

Separate model loading, request latency and episode duration. Collect layer comparisons in a different run to avoid synchronization overhead.
