module

/-
  K3-Q, the specification formalized in Lean 4.

  The root module imports the whole development: the
  spec's normative functions are defined here and their laws proved; the Rust
  machine is not linked by a proof. The trust base is Lean's kernel, BLAKE3
  (assumed collision resistant), and the LUT data (anchored independently by
  `reference/lut_vectors.py`).
-/
public import K3Q.Primitives
public import K3Q.TextVectors
public import K3Q.KF19
public import K3Q.Blake3Impl
public import K3Q.Tree
public import K3Q.Products
public import K3Q.Decode
public import K3Q.Lut
public import K3Q.Norm
public import K3Q.Sampler
public import K3Q.Decision
public import K3Q.Commit
public import K3Q.Packing
public import K3Q.Attn
public import K3Q.Encoder
public import K3Q.Doubling
public import K3Q.AF1
public import K3Q.MXFP4
public import K3Q.Bytes
public import K3Q.Serialize
public import K3Q.StateBytes
public import K3Q.Forward
public import K3Q.Compose
public import K3Q.ListRoot
public import K3Q.Collision
public import K3Q.TreeExtract
public import K3Q.AttnRes
public import K3Q.Bounds
public import K3Q.MLA
public import K3Q.KDA
public import K3Q.MoE
public import K3Q.FakeQuant
public import K3Q.ALog
public import K3Q.MXFP8
public import K3Q.Align
public import K3Q.TopP
public import K3Q.Opening
public import K3Q.StateParse
public import K3Q.Config
public import K3Q.NormOut
public import K3Q.Head
public import K3Q.Dense
public import K3Q.Trench
public import K3Q.SpecRoot
public import K3Q.ModelRoot
public import K3Q.OpsRoot
public import K3Q.StateRootOf
public import K3Q.StateRootBinds
public import K3Q.RootsBind
public import K3Q.Admission
public import K3Q.RequestWire
public import K3Q.PostWire
public import K3Q.PostStream
public import K3Q.PostOrder
public import K3Q.DecisionAdmission
public import K3Q.DecisionWire
public import K3Q.DecisionPostWire
public import K3Q.KF19Converse
public import K3Q.StateConverse
public import K3Q.EvidenceWire
public import K3Q.TranscriptWire
public import K3Q.DecisionStream
public import K3Q.DecisionScore
public import K3Q.DsaThreshold
public import K3Q.DsaSorted
