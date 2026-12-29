# refactory_packages (the packs)

Area guide for `refactory/refactory_packages/`. The root [AGENTS.md](../../AGENTS.md) applies too.

- A new pack gets its own `core` or `product` entry under `refactory_packages` in
  [boundary.json](../refactory_dsh/data/boundary.json); its submodules share it.
- A pack composes the core building blocks and registers through its package
  (`Package.optimizers`, `Package.strategies`); see
  [Adding an optimization method](../docs/methods.md).
- The library never names a pack: packs are found by the registry's discovery
  (`refactory/refactory_dsh/registry.py`), not imported by core code.
