Closes #7

R42-T042: Deterministic split manifest (Hansuman Lenka, 2601010144)

- Simulated 6-record text fixture (t1..t6) in course-labs/r42-t042, schema record_id/text/label
- Seeded sha256 ordering -> train t1,t2,t3,t6 / val t5 / test t4; optional group_id and timestamp isolation
- 9 unit tests, all pass; evidence in work/R42-T042/ (remove from later upstream branch)
- Not a real Sign-language MNIST result; no performance claims
