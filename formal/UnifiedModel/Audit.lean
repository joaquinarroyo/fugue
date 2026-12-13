module

import Lean
import all UnifiedModel.Batches
import all UnifiedModel.Freezing
import all UnifiedModel.Optimizer
import all UnifiedModel.Separability
import all UnifiedModel.SumVersusMean

/-!
Fails the build if any theorem of the project rests on `sorry` or on an axiom other than
Lean's three standard ones.
-/

open Lean in
run_cmd do
  let env ← getEnv
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let mut checked := 0
  for (name, info) in env.constants.toList do
    if (`UnifiedModel).isPrefixOf name && !name.isInternal && info matches .thmInfo _ then
      checked := checked + 1
      for ax in ← collectAxioms name do
        unless allowed.contains ax do throwError "{name} depends on {ax}"
  if checked < 40 then throwError "only {checked} theorems found: is an import missing?"
  logInfo m!"{checked} theorems checked"
