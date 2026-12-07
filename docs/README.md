# Documentation

| Document | Contents |
|---|---|
| [method.md](method.md) | The method, section by section, mapped onto the code — every equation and where it lives |
| [masking.md](masking.md) | Mask construction in operational detail: strategy choice, scene rules, thresholds, debugging |
| [datasets.md](datasets.md) | Dataset layout, capture conditions, record schema, adding a scene |
| [reproduction.md](reproduction.md) | The order of operations, the tables, and the numbers to compare against |

## Reading order

**If you want to use CLAS on your own data:** [datasets.md](datasets.md) →
[method.md](method.md) §1 (prompts) → [masking.md](masking.md) (strategy choice).

**If you want to reproduce a table:** [reproduction.md](reproduction.md).
It names the command for each table and the value to expect.

**If you want to understand a design decision:** [method.md](method.md) ends with
"Design notes" on why records are JSONL, why the strategy map is data and why the
segmentation backend is a protocol.

## Conventions used throughout

**Constraint class names** are capitalised: `Quantity`, `Placement`, `Category`,
`Order`, `Relation`, `Length`, `Color`, plus `Mixed` for compound violations.

**Strategy names** are uppercase acronyms: `SRS` (scene-prior rule), `SDS`
(symmetric difference), `PUS` (position union), `CIS` (change-hint instance
selection), and `OBJ` for the plain object union on the source image.

**Two pass rates exist and are not interchangeable.** *First-round* is before any
retry and belongs to the per-class table; *final* is after the bounded retry and
belongs to the per-category table. Mixing them makes the numbers look
inconsistent.

**Region naming** in the fidelity tables: *full* is the whole image, *inside* the
target region, *outside* its complement. All three are measured against the
source normal image.

**"Target" vs "non-target".** The target region is the constructed mask dilated by
a small margin to absorb the compositing boundary; the non-target region is its
complement. Dilation is there because the editor's output is resampled, so a
one-pixel band at the mask edge always differs and would otherwise register as
leakage.
