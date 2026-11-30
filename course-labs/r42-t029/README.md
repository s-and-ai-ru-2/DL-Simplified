# R42-T029: image record-order robustness

This CPU fixture checks that permuting the six synthetic 4×4 image records leaves predictions identical after alignment by stable `record_id`. Missing fields, duplicate IDs, unsupported pixel values and wrong image shapes fail validation. The toy diagonal rule is a deterministic interface baseline only; this is not a Stanford Dogs dataset experiment or a broad adversarial robustness claim. Run `python3 -m unittest discover -s course-labs/r42-t029 -p "test_*.py"`; standard library only.
