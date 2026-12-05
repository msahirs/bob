# Native automatic differentiation toolchain

The differentiable native solver targets LLVM 21.1.8 and Enzyme revision
`5525ebadc8fd0ca92b3ccfbe51317b0da950bc12`. The revision is a current Enzyme
main commit from 2026-08-06, not an old release tag.

Build and verify the project-local toolchain with:

```bash
scripts/bootstrap_enzyme.sh
```

The script installs the matching LLVM and Clang development packages under
`.toolchains/`, builds both Enzyme plugins, and compiles and executes a
reverse-mode gradient check. Nothing is installed system-wide.

The CMake build compiles each native translation unit to LLVM bitcode, links
the complete native solver with `llvm-link`, and applies the Enzyme pass with:

```text
.toolchains/enzyme-5525ebadc8fd-llvm21-build/Enzyme/LLVMEnzyme-21.so
```

Whole-module transformation is required because the differentiated DFSPH
transition calls shared simulation, boundary, force, and kernel modules.

Topology construction remains a discrete operation. Enzyme differentiates the
fixed-topology numerical transition, including Bender boundary-map evaluation.
The public pullback currently returns derivatives for particle positions,
velocities, volumes, viscosity, and gravity. Neighbour membership and adaptive
iteration counts are held at the values recorded by the forward step.
