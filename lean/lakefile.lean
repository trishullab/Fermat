import Lake
open Lake DSL

package «basics» where
  -- add package configuration options here

require batteries from git
  "https://github.com/leanprover/lean4-batteries" @ "main"

lean_lib «Basics» where
  -- add library configuration options here
