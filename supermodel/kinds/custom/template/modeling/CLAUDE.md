Everything an experiment can run lives in modeling/methods/: one registered Method per idea.
A Method implements run(inputs, out_dir, params, seed): read inputs, write files into out_dir, return nothing.
Use params and seed for everything tunable and random, so a config reproduces the run.
Read nothing under eval/ beyond `inputs`. No scoring, no ledger writes, no metrics here.
To vary a parameter, change the experiment config; write a new Method only when the logic differs.
Register with @register_method("name"); a duplicate name raises. Every new method gets a test.
