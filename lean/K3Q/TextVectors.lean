module

/-!
# Shared framing for the conformance vector readers

A vector line is dispatched on its first REAL token: the line's outer whitespace is trimmed before it is split, so
an indented record is a record (never a blank line that vanishes). Blank lines — including
whitespace-only ones — and full-line comments are the file's own framing; everything else is a record and must be
owned by the reader or explicitly listed as a sibling. The same `file:line:tag: reason` shape is used on every
malformed or unparsable record.
-/

@[expose] public section

namespace K3Q

/-- The fields of a vector line: outer whitespace trimmed, split on spaces, empty fields dropped. -/
def vectorFields (line : String) : List String :=
  (line.trimAscii.toString.splitOn " ").filter (· ≠ "")

/-- The file's own framing: a blank line (including whitespace-only) or a full-line comment. -/
def vectorBlankOrComment (line : String) : Bool :=
  let t := line.trimAscii.toString
  t = "" || t.startsWith "#"

/-- One diagnostic, with the file, line, tag and reason in the same order on every path. -/
def vectorDiag (file : String) (ln : Nat) (tag reason : String) : String :=
  s!"{file}:{ln}: {tag}: {reason}"

end K3Q
