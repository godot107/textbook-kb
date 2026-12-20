# Live check: old store vs re-ingested store (Retriever, HNSW, k=10)

old: 99064 vectors · new: 598598 vectors (pieces=True) · mean query time old 106 ms, new 599 ms

| set | n | old MRR | new MRR | ΔMRR [95% CI] | old hit@5 | new hit@5 |
|---|---|---|---|---|---|---|
| passage gold | 383 | 0.712 | 0.747 | +0.035 [+0.009, +0.062] | 0.843 | 0.901 |
| position quiz | 258 | 0.645 | 0.770 | +0.125 [+0.083, +0.169] | 0.795 | 0.911 |

Chunk-end quiz items (n=107): MRR old 0.600 -> new 0.792

verify_quote smoke test: real sentence found=True (want True), made-up sentence found=False (want False)

## Spot queries (top 3, default pipeline)

- **Design: contrast between type sizes creates hierarchy**  
  old: [('Non-Designers Design Book', 144), ('Non-Designers Design Book', 145), ('Thinking with Type', 155)]  
  new: [('Non-Designers Design Book', 144), ('Thinking with Type', 155), ('Non-Designers Design Book', 145)]
- **Causal-Inference: instrumental variable exclusion restriction**  
  old: [('Angrist, Pischke - Mastering Metrics (2015)', 126), ('Elements of Causal Inference', 193), ('Causal Inference and Discovery in Python', 311)]  
  new: [('Angrist, Pischke - Mastering Metrics (2015)', 126), ('Elements of Causal Inference', 193), ('Glennerster, Takavarasha - Running Randomized Eval', 147)]
- **Statistics: posterior predictive check**  
  old: [('Bayesian Modeling and Computation in Python', 297), ('Bayesian Modeling and Computation in Python', 62), ('Bayesian Modeling and Computation in Python', 296)]  
  new: [('Bayesian Modeling and Computation in Python', 297), ('Bayesian Modeling and Computation in Python', 87), ('Bayesian Modeling and Computation in Python', 62)]
- **Finance: duration and convexity of a bond**  
  old: [('Weiming - Mastering Python for Finance (2019)', 168), ('Weiming - Mastering Python for Finance (2019)', 169), ('VALUATION AND RISK MANAGEMENT IN ENERGY MARKETS', 214)]  
  new: [('Weiming - Mastering Python for Finance (2019)', 168), ('Weiming - Mastering Python for Finance (2019)', 195), ('Weiming - Mastering Python for Finance (2019)', 169)]
