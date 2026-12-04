# Lake Mendota mixing model

Improve the reconstruction of Lake Mendota's thermocline using a conservative mixing law.
Submit a JSON candidate specifying model weights and mixing parameters. Minimize the objective.
The candidate fields supported by the scientific representation are `model_weights`, `model_share`,
`memory`, `penetration`, `surface_share`, `mix`, `wind_power`, `strat`, `mix_depth`, and `weather`;
optional terms include `depth_memory`, `entrainment`, `storms`, and `entrainment_gate`.
