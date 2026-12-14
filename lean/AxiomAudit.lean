import Lean
import Lean.Util.CollectAxioms
import Lean.Util.FoldConsts
import Lean.Util.InstantiateLevelParams

/-! Local signature and axiom audit of two independently built modules.
From the Lake project run `lake env lean --run AxiomAudit.lean comparator.json`.
Each line of stdout is JSON. Target records report all constants directly referenced
by the solution proof, their defining modules, and Lean's transitive axiom set. -/

open Lean

private structure Config where
  challenge_module : String
  solution_module : String
  theorem_names : Array String
  permitted_axioms : Array String
  deriving FromJson

private def origin? (env : Environment) (n : Name) : Option Name := do
  let i ← env.getModuleIdxFor? n
  env.header.moduleNames[i.toNat]?

private def theoremIn (env : Environment) (mod n : Name) : IO TheoremVal := do
  unless origin? env n == some mod do
    throw <| IO.userError s!"{mod} does not declare {n}"
  let some (.thmInfo v) := env.checked.get.find? n
    | throw <| IO.userError s!"{mod}.{n} is not a theorem"
  return v

/-- Preserve binder visibility, constants and all arguments. De Bruijn indices already
encode binding. Variable names, universe parameter names and elaborator metadata can differ. -/
private def stripBinderNames : Expr → Expr
  | .forallE _ t b i => .forallE .anonymous (stripBinderNames t) (stripBinderNames b) i
  | .lam _ t b i => .lam .anonymous (stripBinderNames t) (stripBinderNames b) i
  | .letE _ t v b d => .letE .anonymous (stripBinderNames t) (stripBinderNames v) (stripBinderNames b) d
  | .app f x => .app (stripBinderNames f) (stripBinderNames x)
  | .proj n i e => .proj n i (stripBinderNames e)
  | .mdata _ e => stripBinderNames e
  | other => other

private def signature (v : TheoremVal) : Expr :=
  let levels := (List.range v.levelParams.length).map fun i => Level.param (.num `u i)
  stripBinderNames (v.type.instantiateLevelParams v.levelParams levels)

private def kind : ConstantInfo → String
  | .thmInfo _ => "theorem"
  | .defnInfo _ => "definition"
  | .axiomInfo _ => "axiom"
  | .opaqueInfo _ => "opaque"
  | .ctorInfo _ => "constructor"
  | .inductInfo _ => "inductive"
  | .recInfo _ => "recursor"
  | .quotInfo _ => "quotient"

private def record (challenge solution : Environment) (cfg : Config) (n : Name) : IO (Bool × Json) := do
  let c ← theoremIn challenge cfg.challenge_module.toName n
  let s ← theoremIn solution cfg.solution_module.toName n
  let ct := signature c
  let st := signature s
  let same := c.levelParams.length == s.levelParams.length && Expr.equal ct st
  let shared := ct.getUsedConstants.all fun k => origin? challenge k == origin? solution k
  let axs ← (collectAxioms n : CoreM (Array Name)).toIO'
    {fileName := "<AxiomAudit>", fileMap := default} {env := solution}
  let rejected := axs.filter fun a => a == `sorryAx || !cfg.permitted_axioms.contains a.toString
  let deps := s.value.getUsedConstants.qsort Name.lt
  let uses := deps.map fun k => Json.mkObj [
    ("name", toJson k.toString), ("module", toJson ((origin? solution k).map toString)),
    ("kind", toJson ((solution.checked.get.find? k).map kind))]
  let ok := same && shared && rejected.isEmpty
  return (ok, Json.mkObj [("record", "target"), ("target", toJson n.toString),
    ("signature_match", toJson same), ("shared_signature_constants", toJson shared),
    ("axioms", toJson (axs.map toString)), ("rejected_axioms", toJson (rejected.map toString)),
    ("direct_constants", Json.arr uses), ("passed", toJson ok)])

def main (args : List String) : IO UInt32 := do
  let path ← match args with
    | [] => pure "comparator.json"
    | [p] => pure p
    | _ => throw <| IO.userError "usage: lake env lean --run AxiomAudit.lean [comparator.json]"
  let cfg : Config ← IO.ofExcept <| (Json.parse (← IO.FS.readFile path)) >>= fromJson?
  unless cfg.challenge_module != cfg.solution_module && !cfg.theorem_names.isEmpty &&
      cfg.theorem_names.toList.Nodup do
    throw <| IO.userError "expected distinct modules and a nonempty list of unique targets"
  initSearchPath (← findSysroot)
  let challenge ← importModules #[{module := cfg.challenge_module.toName}] {}
  unsafe enableInitializersExecution
  let solution ← importModules #[{module := cfg.solution_module.toName}] {} (loadExts := true)
  if solution.header.moduleNames.contains cfg.challenge_module.toName then
    throw <| IO.userError "solution imports challenge"
  let mut passed := true
  for name in cfg.theorem_names do
    try
      let (ok, entry) ← record challenge solution cfg name.toName
      IO.println entry.compress
      passed := passed && ok
    catch e =>
      passed := false
      IO.println (Json.mkObj [("record", "target"), ("target", toJson name),
        ("passed", toJson false), ("error", toJson e.toString)]).compress
  IO.println (Json.mkObj [("record", "summary"), ("targets", toJson cfg.theorem_names.size),
    ("passed", toJson passed)]).compress
  return if passed then 0 else 1
