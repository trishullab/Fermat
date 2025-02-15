import Lake
open Lake DSL

package «basics» where
  -- add package configuration options here

require "leanprover-community" / "batteries" @ git "main"

lean_lib «Basics» where
  -- add library configuration options here
