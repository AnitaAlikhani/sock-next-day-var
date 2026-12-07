# The public SOCK code

This project uses the authors' public code unchanged, at one fixed version:

```bash
git clone https://github.com/konmue/sock third_party/sock
git -C third_party/sock checkout 6459b1cc572e42e2a1973c5f02b3ce882263fbca
```

Paper: K. J. Mueller, N. Zozoulenko, B. Wood, T. Cass, L. Gonon, "Generating Financial Time Series by Matching
Random Convolutional Features", arXiv:2606.05138. Code licence: Apache 2.0.
Only four of its modules are imported: `sock.sock` (the feature map), `sock.generators` (the generator),
`sock.utils` (learning-rate schedule, seeding) and `sock.eval.metrics` (the three realism scores).
