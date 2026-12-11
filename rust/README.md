# ring-newman / rust

The Python module `ringbox_rs` Ring Newman runs its world and pilots in: the Ringbox core (REBOUND moons, grain
gravity, ring rules), ship P's planner and the team pilot for ships A and B. A snapshot of the same crates as
[shader-rust](https://github.com/marx161-cmd/shader-rust), at a later state (the team brain, dual / polar goal
steps); the published Ringbox shader keeps using shader-rust's build.

```sh
cargo build --release
mkdir -p ~/.local/lib/ring-newman
cp target/release/libringbox_rs.so ~/.local/lib/ring-newman/ringbox_rs.so
```

(`RING_NEWMAN_RS_LIB` points the shader at another folder.)

- REBOUND 5.2.2 by Hanno Rein and contributors, GPL-3.0, vendored in `crates/rebound-sys/vendor`.
- `reference/ringbox-brain/...`: the Python originals two parity tests hash.

Tests: `cargo test --release --no-fail-fast`. Known failure: `ringbox-core` `losslog::md5_json_npy` pins a hash of
`reference/ringbox-brain/.../sim.py` that changed after it was written.
