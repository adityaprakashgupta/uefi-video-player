//! Spectrum Huffman codebook **wire** layer — ISO/IEC 14496-3
//! §4.6.3 + Annex 4.A (Tables 4.A.2 … 4.A.12).
//!
//! Round 213 landed [`crate::spectral_codebook`] — the §4.6.3.3 index ↔
//! n-tuple translation, the §4.6.3 sign-bit fix-up, and the codebook-11
//! ESC sequence. That module does **not** carry the Huffman codeword
//! tables themselves: it operates on the *index* the wire bitstream
//! decodes to, leaving the codeword ↔ index mapping for this module
//! to own.
//!
//! Round 219 landed the first of the eleven spectrum Huffman
//! codebooks — **Table 4.A.2, "Spectrum Huffman Codebook 1"**. Round
//! 226 added the second — **Table 4.A.3, "Spectrum Huffman Codebook
//! 2"**. Round 231 added the third — **Table 4.A.4, "Spectrum Huffman
//! Codebook 3"**. Round 234 added the fourth — **Table 4.A.5, "Spectrum
//! Huffman Codebook 4"**. Round 238 added the fifth — **Table 4.A.6,
//! "Spectrum Huffman Codebook 5"** — the first **pair** (`dim = 2`)
//! book and the first book to widen its codewords to 13 bits. Round
//! 241 adds the sixth — **Table 4.A.7, "Spectrum Huffman Codebook
//! 6"** — the second pair book, sharing the Codebook 5 Table 4.95
//! row shape (`signed`, `dim = 2`, `LAV = 4`) but tightening the
//! codeword ceiling back down to 11 bits. Round 244 adds the
//! seventh — **Table 4.A.8, "Spectrum Huffman Codebook 7"** — the
//! first **unsigned pair** book (Table 4.95 row 7: `unsigned_cb = 1`,
//! `dim = 2`, `LAV = 7`), widening the per-coefficient magnitude
//! range to `0..=7` and parking the §4.6.3.3 zero-tuple `(0, 0)` at
//! index 0 with a single-bit `0` codeword. Round 250 adds the
//! eighth — **Table 4.A.9, "Spectrum Huffman Codebook 8"** — the
//! second **unsigned pair** book, sharing the Codebook 7 Table 4.95
//! row shape (`unsigned_cb = 1`, `dim = 2`, `LAV = 7` → 64 entries
//! indexed `0..=63`) but tightening the codeword ceiling down to
//! 10 bits and migrating the shortest codeword off the §4.6.3.3
//! zero-tuple `(0, 0)` at index 0 (which now carries a 5-bit
//! `0b01110`) onto the interior tuple `(1, 1)` at index 9 (which
//! carries the 3-bit `0b000`). Round 253 adds the ninth — **Table
//! 4.A.10, "Spectrum Huffman Codebook 9"** — the first
//! **expanded-LAV unsigned pair** book (Table 4.95 row 9:
//! `unsigned_cb = 1`, `dim = 2`, `LAV = 12`), exercising the
//! §4.6.3.3 universe expansion to a `(12 + 1)^2 = 13^2 = 169`-entry
//! lattice indexed `0..=168` with each `(y, z)` coefficient in
//! `0..=12`. Codebook 9 parks the §4.6.3.3 zero-tuple `(0, 0)` at
//! index 0 with a single-bit `0` codeword (matching the head-
//! placement of Codebook 7) and pins the far corner `(12, 12)` at
//! index 168 with a 15-bit `0x7fff` — the widest codeword among
//! the non-ESC spectrum books.
//! Codebooks 1 and 2 share the same Table 4.95
//! row shape (`signed`, `dim = 4`, `LAV = 1` → `3^4 = 81` entries
//! indexed `0..=80`); Codebooks 3 and 4 share the unsigned dim-4
//! shape (Table 4.95 rows 3 and 4 both: `unsigned_cb = 1`, `dim = 4`,
//! `LAV = 2` → `3^4 = 81` entries indexed `0..=80`, with sign bits
//! following the Huffman codeword for every non-zero coefficient per
//! §4.6.3.3); Codebooks 5 and 6 share the signed pair shape
//! (Table 4.95 rows 5 and 6 both: `unsigned_cb = 0`, `dim = 2`,
//! `LAV = 4` → `(2 * 4 + 1)^2 = 9^2 = 81` entries indexed `0..=80`,
//! each tuple coefficient in `-4..=+4`, signed-book so no sign-bit
//! suffix is required after the codeword). Codebook 7 is the first
//! unsigned pair book (Table 4.95 row 7: `unsigned_cb = 1`, `dim = 2`,
//! `LAV = 7` → `(7 + 1)^2 = 8^2 = 64` entries indexed `0..=63`, each
//! tuple coefficient in `0..=7`, sign-bit suffix follows the codeword
//! for each non-zero coefficient per §4.6.3.3); Codebook 8 shares
//! the same unsigned dim-2 LAV-7 shape (Table 4.95 row 8 column-for-
//! column matches row 7 except for the `Codebook listed in Table`
//! cell pointing at Table 4.A.9). Codebook 9 (Table 4.95 row 9)
//! widens the per-coefficient ceiling to `LAV = 12` — the §4.6.3.3
//! universe grows from `8 × 8 = 64` to `13 × 13 = 169` entries —
//! making it the largest of the non-ESC spectrum books.
//! Round 255 adds the tenth — **Table 4.A.11, "Spectrum Huffman
//! Codebook 10"** — the second **expanded-LAV unsigned pair** book
//! (Table 4.95 row 10: `unsigned_cb = 1`, `dim = 2`, `LAV = 12` →
//! 169 entries indexed `0..=168`, the same `13 × 13` universe
//! Codebook 9 covers). Codebook 10 trades Codebook 9's
//! zero-tuple-at-the-1-bit-head distribution for a flatter codeword
//! profile: the zero-tuple `(0, 0)` at index 0 now carries a 6-bit
//! `0b100010` (`0x22`), the shortest slot (4 bits, codeword `0b0000`)
//! migrates onto the interior `(1, 1)` tuple at index 14, and the
//! codeword ceiling pulls down from Codebook 9's 15 bits to **12
//! bits** — matching the head-displacement pattern Codebook 8 uses
//! relative to Codebook 7 (one row lifted from the 1-bit slot,
//! shortest codeword moved off the zero-tuple) but at the wider
//! `LAV = 12` universe.
//! Round 259 adds the eleventh — **Table 4.A.12, "Spectrum Huffman
//! Codebook 11"** — the only **ESC** spectrum book (Table 4.95
//! row 11: `unsigned_cb = 1`, `dim = 2`, `LAV = 16` with an ESC
//! threshold of `8191` — the §4.6.1.3 `x_quant` ceiling). The
//! §4.6.3.3 in-band universe widens to a `17 × 17 = 289`-entry
//! lattice indexed `0..=288` with each `(y, z)` coefficient in
//! `0..=16`; a coefficient value of `16` in either slot is the
//! §4.6.3.3 `escape_flag` whose actual magnitude is reconstructed
//! from the `escape_sequence` (`escape_prefix` of N `1`s, a `0`
//! `escape_separator`, and an `(N + 4)`-bit `escape_word`) bridged
//! by [`crate::spectral_codebook::decode_esc_value`] /
//! [`crate::spectral_codebook::encode_esc_value`] — both already
//! landed in round 213, separate from the Huffman codeword this
//! module carries. Codebook 11 parks the zero-tuple `(0, 0)` at
//! index 0 with the shortest 4-bit codeword `0b0000`, shares that
//! 4-bit floor with the interior `(1, 1)` pair at index 18 (the
//! second 4-bit slot, codeword `0b0001`), pins the half-ESC tuples
//! `(0, 16)` and `(16, 0)` to 10-bit `0x38e` (index 16) and 9-bit
//! `0x1c2` (index 272), and parks the full-ESC corner `(16, 16)`
//! at index 288 with the surprisingly short 5-bit `0b00100`
//! (`0x04`) — the wire layout extends with two sign bits and two
//! escape sequences for that corner, so the Huffman codeword
//! itself stays short. The codeword ceiling matches Codebook 10's
//! 12 bits — exactly six rows reach it (indices 12, 14, 15, 255,
//! 269, 270) — because Codebook 11 pushes its tail distribution
//! out of the Huffman table and into the §4.6.3 ESC sequence.
//! With Codebook 11 the per-codebook AAC spectrum Huffman tables
//! are complete (Tables 4.A.2 through 4.A.12 all land in this
//! module); the next step is the §4.4.6 `spectral_data()` wire
//! walker that loops over scalefactor bands and dispatches per-band
//! onto the codebook chosen by `section_data()`.
//!
//! ## Codebook 1 invariants (Table 4.A.2)
//!
//! | property               | value     | source                       |
//! |------------------------|-----------|------------------------------|
//! | dimension              | 4         | Table 4.95 row 1, column 3   |
//! | `unsigned_cb`          | 0 (signed)| Table 4.95 row 1, column 2   |
//! | LAV                    | 1         | Table 4.95 row 1, column 4   |
//! | entry count            | `3^4 = 81`| `(2 * 1 + 1)^4` per §4.6.3.3 |
//! | maximum codeword length| 11 bits   | Table 4.A.2 column 2 maximum |
//! | shortest codeword      | 1 bit     | Table 4.A.2 row 40 (index 40)|
//! | shortest codeword value| `0`       | Table 4.A.2 row 40           |
//! | Kraft equality         | 2048 = 2¹¹| see `hcod1_is_complete`    |
//!
//! Index 40 is `(w, x, y, z) = (0, 0, 0, 0)` per §4.6.3.3 — the
//! zero-tuple gets the single-bit codeword because zero-tuples are
//! the modal spectrum n-tuple in any non-silent frame.
//!
//! ## Wire representation in memory
//!
//! Codewords are stored right-aligned within a `u16`: the MSB of the
//! wire codeword sits at bit `length − 1`, the LSB at bit `0`. To emit
//! bit-for-bit, [`hcod1_encode`] returns `(length, codeword)` and the
//! caller passes them straight to
//! [`crate::core_shim::bits::BitWriter::write_u32`].
//!
//! ## Codebook 2 invariants (Table 4.A.3)
//!
//! | property               | value     | source                       |
//! |------------------------|-----------|------------------------------|
//! | dimension              | 4         | Table 4.95 row 2, column 3   |
//! | `unsigned_cb`          | 0 (signed)| Table 4.95 row 2, column 2   |
//! | LAV                    | 1         | Table 4.95 row 2, column 4   |
//! | entry count            | `3^4 = 81`| `(2 * 1 + 1)^4` per §4.6.3.3 |
//! | maximum codeword length| 9 bits    | Table 4.A.3 column 2 maximum |
//! | shortest codeword      | 3 bits    | Table 4.A.3 row 40 (index 40)|
//! | shortest codeword value| `0`       | Table 4.A.3 row 40           |
//! | Kraft equality         | 512 = 2⁹  | see `hcod2_is_complete`    |
//!
//! Codebook 2 covers the same `3^4 = 81` signed 4-tuple universe as
//! Codebook 1, with each coefficient in `(-1, 0, +1)`. The encoder
//! chooses between the two books per-section based on
//! `section_data()`'s `sect_cb` field; the choice reflects which book
//! gives the shorter overall bit count for the section's tuple
//! statistics. Index 40 is `(w, x, y, z) = (0, 0, 0, 0)` in both
//! books; in Codebook 2 it carries the 3-bit codeword `0b000`
//! (vs the single bit `0` in Codebook 1).
//!
//! ## Codebook 3 invariants (Table 4.A.4)
//!
//! | property               | value      | source                       |
//! |------------------------|------------|------------------------------|
//! | dimension              | 4          | Table 4.95 row 3, column 3   |
//! | `unsigned_cb`          | 1 (unsigned)| Table 4.95 row 3, column 2  |
//! | LAV                    | 2          | Table 4.95 row 3, column 4   |
//! | entry count            | `3^4 = 81` | `(2 + 1)^4` per §4.6.3.3     |
//! | maximum codeword length| 16 bits    | Table 4.A.4 column 2 maximum |
//! | shortest codeword      | 1 bit      | Table 4.A.4 row 0 (index 0)  |
//! | shortest codeword value| `0`        | Table 4.A.4 row 0            |
//! | Kraft equality         | 65536 = 2¹⁶| see `hcod3_is_complete`    |
//!
//! Codebook 3 is the first *unsigned* spectrum book: the Huffman
//! codeword conveys the magnitude n-tuple (each coefficient in
//! `0..=LAV = 0..=2`) and each non-zero coefficient is followed by a
//! single sign bit per §4.6.3.3 (the sign bits travel in
//! low-frequency-first order: `w`, `x`, `y`, `z`). The zero-tuple
//! `(0, 0, 0, 0)` is at *index 0* (not 40 as in the signed books)
//! because the unsigned modulus-3 polynomial puts all-zero at the
//! origin; it carries the single bit codeword `0`. The §4.6.3.3
//! sign-bit suffix is exposed by
//! [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits) /
//! [`derive_sign_bits`](crate::spectral_codebook::derive_sign_bits)
//! and is *not* part of the Huffman codeword itself — this module's
//! `hcod3_encode` / `hcod3_decode` cover the codeword only.
//!
//! ## Codebook 4 invariants (Table 4.A.5)
//!
//! | property               | value      | source                       |
//! |------------------------|------------|------------------------------|
//! | dimension              | 4          | Table 4.95 row 4, column 3   |
//! | `unsigned_cb`          | 1 (unsigned)| Table 4.95 row 4, column 2  |
//! | LAV                    | 2          | Table 4.95 row 4, column 4   |
//! | entry count            | `3^4 = 81` | `(2 + 1)^4` per §4.6.3.3     |
//! | maximum codeword length| 12 bits    | Table 4.A.5 column 2 maximum |
//! | shortest codeword      | 4 bits     | Table 4.A.5 row 40 (index 40)|
//! | shortest codeword value| `0`        | Table 4.A.5 row 40           |
//! | Kraft equality         | 4096 = 2¹² | see `hcod4_is_complete`    |
//!
//! Codebook 4 shares Codebook 3's unsigned dim-4 LAV-2 tuple universe
//! (Table 4.95 row 4 is identical to row 3 except for the `Codebook
//! listed in Table` column) but uses a different per-row Huffman
//! length tuning for a different encoder target-statistics. Where
//! Codebook 3 puts the zero-tuple at index 0 with a single-bit
//! codeword and lets the magnitude-2 tuples climb to a 16-bit
//! maximum, Codebook 4 puts the zero-tuple at the *same* §4.6.3.3
//! polynomial position (index 0 maps the unsigned `(0, 0, 0, 0)`
//! tuple via the `((w*3 + x)*3 + y)*3 + z` evaluation with no offset)
//! — but the codeword assignment lifts the zero-tuple to a 4-bit
//! codeword (`0b0111`) and parks the *shortest* codeword (4 bits
//! `0b0000`) at **index 40** instead. The maximum codeword length is
//! **12 bits** (vs 16 for Codebook 3), and two distinct rows reach
//! that length: index 62 (`0xfff`) and index 74 (`0xffe`). The
//! shorter overall code length distribution makes Codebook 4 a
//! better fit for sections whose magnitude statistics are flatter
//! across the `(0, 0, 0, 0) .. (2, 2, 2, 2)` range than Codebook 3's
//! zero-heavy target. The §4.6.3.3 sign-bit suffix is again exposed
//! by [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits)
//! / [`derive_sign_bits`](crate::spectral_codebook::derive_sign_bits)
//! and is *not* part of the Huffman codeword itself — this module's
//! `hcod4_encode` / `hcod4_decode` cover the codeword only.
//!
//! ## Codebook 5 invariants (Table 4.A.6)
//!
//! | property               | value      | source                       |
//! |------------------------|------------|------------------------------|
//! | dimension              | 2 (pair)   | Table 4.95 row 5, column 3   |
//! | `unsigned_cb`          | 0 (signed) | Table 4.95 row 5, column 2   |
//! | LAV                    | 4          | Table 4.95 row 5, column 4   |
//! | entry count            | `9^2 = 81` | `(2 * 4 + 1)^2` per §4.6.3.3 |
//! | maximum codeword length| 13 bits    | Table 4.A.6 column 2 maximum |
//! | shortest codeword      | 1 bit      | Table 4.A.6 row 40 (index 40)|
//! | shortest codeword value| `0`        | Table 4.A.6 row 40           |
//! | Kraft equality         | 8192 = 2¹³ | see `hcod5_is_complete`    |
//!
//! Codebook 5 is the first **pair** book — the §4.6.3.3 translation
//! consumes two coefficients per Huffman codeword (`(y, z)`) rather
//! than four (`(w, x, y, z)`) — and the first book to widen the
//! per-coefficient quantised range to `-4..=+4` (LAV = 4). The pair
//! universe stays at 81 entries because `(2 * 4 + 1)^2 = 9^2 = 81`
//! coincides with the dim-4 LAV-1 / LAV-2 universes of Codebooks
//! 1..=4. Index 40 carries the §4.6.3.3 zero-tuple `(0, 0)` — the
//! `(modulus = 9, offset = 4)` polynomial evaluation puts the
//! origin at the centre of the index range, not at the edges as in
//! the unsigned books (Codebooks 3 and 4 placed `(0, 0, 0, 0)` at
//! index 0). The shortest codeword (1 bit `0`) parks at index 40
//! — the same zero-tuple position as Codebook 1 (whose dim-4 origin
//! also lands at the row-40 centre via the same signed-book
//! polynomial). The maximum codeword length is **13 bits** — one
//! more than Codebook 4's 12-bit ceiling and three less than
//! Codebook 3's 16-bit reach — and exactly four rows occupy the
//! 13-bit ceiling: indices 0, 8, 72, and 80 (the four corners
//! `(-4, -4)`, `(-4, +4)`, `(+4, -4)`, `(+4, +4)` of the
//! `9 × 9` signed pair lattice). Because Codebook 5 is **signed**,
//! the §4.6.3.3 sign-bit suffix is *not* emitted after the
//! codeword — every coefficient's sign is baked into the index
//! itself via the `offset = LAV = 4` shift.
//!
//! ## Codebook 6 invariants (Table 4.A.7)
//!
//! | property               | value      | source                       |
//! |------------------------|------------|------------------------------|
//! | dimension              | 2 (pair)   | Table 4.95 row 6, column 3   |
//! | `unsigned_cb`          | 0 (signed) | Table 4.95 row 6, column 2   |
//! | LAV                    | 4          | Table 4.95 row 6, column 4   |
//! | entry count            | `9^2 = 81` | `(2 * 4 + 1)^2` per §4.6.3.3 |
//! | maximum codeword length| 11 bits    | Table 4.A.7 column 2 maximum |
//! | shortest codeword      | 4 bits     | Table 4.A.7 row 40 (index 40)|
//! | shortest codeword value| `0`        | Table 4.A.7 row 40           |
//! | Kraft equality         | 2048 = 2¹¹| see `hcod6_is_complete`    |
//!
//! ## Codebook 7 invariants (Table 4.A.8)
//!
//! | property               | value      | source                       |
//! |------------------------|------------|------------------------------|
//! | dimension              | 2 (pair)   | Table 4.95 row 7, column 3   |
//! | `unsigned_cb`          | 1 (unsigned)| Table 4.95 row 7, column 2  |
//! | LAV                    | 7          | Table 4.95 row 7, column 4   |
//! | entry count            | `8^2 = 64` | `(7 + 1)^2` per §4.6.3.3     |
//! | maximum codeword length| 12 bits    | Table 4.A.8 column 2 maximum |
//! | shortest codeword      | 1 bit      | Table 4.A.8 row 0 (index 0)  |
//! | shortest codeword value| `0`        | Table 4.A.8 row 0            |
//! | Kraft equality         | 4096 = 2¹²| see `hcod7_is_complete`    |
//!
//! Codebook 7 is the first **unsigned pair** spectrum book — the
//! §4.6.3.3 translation consumes two coefficients per Huffman codeword
//! (`(y, z)`) with each coefficient in `0..=LAV = 0..=7`. The pair
//! universe has `(7 + 1)^2 = 64` entries indexed `0..=63`, a notable
//! drop from the 81-entry universe of Codebooks 1..=6 — the higher
//! per-coefficient ceiling (LAV = 7 vs LAV = 1, 2, 4 in the earlier
//! books) trades dimensionality for range. Like the unsigned dim-4
//! books (Codebooks 3 and 4) the zero-tuple sits at *index 0* (not
//! 40 as in the signed books); the unsigned polynomial
//! `idx = y * (LAV + 1) + z = y * 8 + z` puts all-zero at the origin
//! and the maximum tuple `(7, 7)` at index 63. The single-bit
//! codeword `0` parks at index 0 — the same shortest-codeword position
//! as Codebook 3. The §4.6.3.3 sign-bit suffix applies after every
//! non-zero coefficient (the sign bits travel in low-frequency-first
//! order: `y`, `z`); the suffix is exposed by
//! [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits) /
//! [`derive_sign_bits`](crate::spectral_codebook::derive_sign_bits)
//! and is *not* part of the Huffman codeword itself — this module's
//! `hcod7_encode` / `hcod7_decode` cover the codeword only.
//!
//! ## Codebook 8 invariants (Table 4.A.9)
//!
//! | property               | value      | source                       |
//! |------------------------|------------|------------------------------|
//! | dimension              | 2 (pair)   | Table 4.95 row 8, column 3   |
//! | `unsigned_cb`          | 1 (unsigned)| Table 4.95 row 8, column 2  |
//! | LAV                    | 7          | Table 4.95 row 8, column 4   |
//! | entry count            | `8^2 = 64` | `(7 + 1)^2` per §4.6.3.3     |
//! | maximum codeword length| 10 bits    | Table 4.A.9 column 2 maximum |
//! | shortest codeword      | 3 bits     | Table 4.A.9 row 9 (index 9)  |
//! | shortest codeword value| `0`        | Table 4.A.9 row 9            |
//! | Kraft equality         | 1024 = 2¹⁰| see `hcod8_is_complete`    |
//!
//! Codebook 8 shares Codebook 7's unsigned pair tuple universe
//! (Table 4.95 row 8 is identical to row 7 except for the `Codebook
//! listed in Table` column) but uses a different per-row Huffman
//! length tuning. Where Codebook 7 pins the §4.6.3.3 zero-tuple
//! `(0, 0)` to index 0 with the single-bit codeword `0` and lets
//! the upper-right quadrant of the lattice climb to a 12-bit
//! ceiling, Codebook 8 lifts the zero-tuple at index 0 to a 5-bit
//! `0b01110` and migrates the shortest codeword (3 bits `0b000`) to
//! **index 9** — the unsigned-polynomial position of the interior
//! tuple `(y, z) = (1, 1)` (`idx = 1 * 8 + 1 = 9`). The maximum
//! codeword length is **10 bits**; exactly four rows reach the
//! ceiling: indices 7 (`0x3fe`), 47 (`0x3fc`), 56 (`0x3fd`), and
//! 63 (`0x3ff`) — the rarest pair magnitudes (one or two
//! coefficients at the LAV cap). The flatter, lower-ceiling
//! codeword distribution makes Codebook 8 a better fit for sections
//! whose magnitude statistics put weight on the `(1, 1)` interior
//! rather than the `(0, 0)` zero-tuple corner Codebook 7
//! optimises. Because Codebook 8 is unsigned, the §4.6.3.3 sign-bit
//! suffix follows the Huffman codeword on the wire — one sign bit
//! per non-zero coefficient, low-frequency-first — and is exposed
//! by [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits)
//! / [`derive_sign_bits`](crate::spectral_codebook::derive_sign_bits)
//! and is *not* part of the Huffman codeword itself — this module's
//! `hcod8_encode` / `hcod8_decode` cover the codeword only.
//!
//! ## Codebook 9 invariants (Table 4.A.10)
//!
//! | property               | value         | source                        |
//! |------------------------|---------------|-------------------------------|
//! | dimension              | 2 (pair)      | Table 4.95 row 9, column 3    |
//! | `unsigned_cb`          | 1 (unsigned)  | Table 4.95 row 9, column 2    |
//! | LAV                    | 12            | Table 4.95 row 9, column 4    |
//! | entry count            | `13^2 = 169`  | `(12 + 1)^2` per §4.6.3.3     |
//! | maximum codeword length| 15 bits       | Table 4.A.10 column 2 maximum |
//! | shortest codeword      | 1 bit         | Table 4.A.10 row 0 (index 0)  |
//! | shortest codeword value| `0`           | Table 4.A.10 row 0            |
//! | Kraft equality         | 32768 = 2¹⁵   | see `hcod9_is_complete`     |
//!
//! Codebook 9 is the first **expanded-LAV pair** spectrum book — it
//! steps away from the `8 × 8` unsigned pair lattice Codebooks 7 and
//! 8 share and widens the per-coefficient ceiling from `7` to `12`,
//! producing a `13 × 13 = 169`-entry universe indexed `0..=168` with
//! each `(y, z)` coefficient in `0..=12`. The §4.6.3.3 unsigned
//! polynomial `idx = y * (LAV + 1) + z = y * 13 + z` parks the
//! zero-tuple `(0, 0)` at index 0 — the same head placement
//! Codebook 7 uses — and pins the maximum tuple `(12, 12)` at index
//! 168 (the far corner of the `13 × 13` unsigned lattice). The
//! single-bit codeword `0` lives at index 0, matching the
//! shortest-slot placement Codebook 7 also uses for its zero-tuple.
//! The maximum codeword length is **15 bits** — a 5-bit jump up
//! from Codebook 8's 10-bit ceiling and the widest non-ESC spectrum
//! codeword in the entire Annex 4.A book set — reflecting the
//! `169 / 64 ≈ 2.6×` universe expansion that widens the
//! distribution's tail. Exactly four rows reach the 15-bit ceiling:
//! indices 142 (`0x7ffc`), 154 (`0x7ffd`), 155 (`0x7ffe`), and 168
//! (`0x7fff`) — the rarest pair magnitudes, sitting near the
//! `LAV = 12` cap. The table is a **complete** 15-bit prefix code
//! (Kraft equality `Σ 2^(15 − L) = 32768 = 2¹⁵`), exhaustively
//! verified by walking every 15-bit prefix and asserting each maps
//! to exactly one entry. Because Codebook 9 is unsigned, the
//! §4.6.3.3 sign-bit suffix follows the Huffman codeword on the
//! wire — one sign bit per non-zero coefficient, low-frequency-
//! first — and is exposed by
//! [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits) /
//! [`derive_sign_bits`](crate::spectral_codebook::derive_sign_bits)
//! and is *not* part of the Huffman codeword itself — this module's
//! `hcod9_encode` / `hcod9_decode` cover the codeword only.
//!
//! ## Codebook 10 invariants (Table 4.A.11)
//!
//! | property               | value         | source                        |
//! |------------------------|---------------|-------------------------------|
//! | dimension              | 2 (pair)      | Table 4.95 row 10, column 3   |
//! | `unsigned_cb`          | 1 (unsigned)  | Table 4.95 row 10, column 2   |
//! | LAV                    | 12            | Table 4.95 row 10, column 4   |
//! | entry count            | `13^2 = 169`  | `(12 + 1)^2` per §4.6.3.3     |
//! | maximum codeword length| 12 bits       | Table 4.A.11 column 2 maximum |
//! | shortest codeword      | 4 bits        | Table 4.A.11 row 14 (index 14)|
//! | shortest codeword value| `0`           | Table 4.A.11 row 14           |
//! | Kraft equality         | 4096 = 2¹²    | see `hcod10_is_complete`    |
//!
//! Codebook 10 shares Codebook 9's expanded-LAV unsigned pair tuple
//! universe (Table 4.95 row 10 is identical to row 9 except for the
//! `Codebook listed in Table` column pointing at Table 4.A.11) but
//! uses a different per-row Huffman length tuning for a different
//! encoder target-statistics. Where Codebook 9 parks the §4.6.3.3
//! zero-tuple `(0, 0)` at index 0 with the single-bit `0` codeword
//! and lets the four rarest pair magnitudes climb to a 15-bit
//! ceiling, Codebook 10 keeps the zero-tuple at index 0 (the
//! §4.6.3.3 polynomial position is fixed by the tuple) but its
//! codeword swells to 6 bits (`0x22`), the shortest 4-bit slot
//! migrates onto the interior `(1, 1)` tuple at index 14 with
//! codeword `0b0000`, and the codeword ceiling pulls down to
//! **12 bits**. Exactly three rows reach the 4-bit floor (indices
//! 14, 15, 27 with codewords `0x0`, `0x1`, `0x2`) and exactly eight
//! rows reach the 12-bit ceiling (indices 12, 129, 142, 155, 165,
//! 166, 167, 168 with codewords `0xffd`, `0xffa`, `0xff9`, `0xffb`,
//! `0xff8`, `0xffe`, `0xffc`, `0xfff`) — the four corners and four
//! near-edges of the `13 × 13` unsigned lattice. The flatter,
//! pull-down distribution makes Codebook 10 a better fit for
//! sections whose magnitude statistics put more weight in the
//! `(1..=4, 1..=4)` interior than Codebook 9's
//! more-zero-tuple-heavy target. The encoder chooses between the
//! two books per-section via `section_data()`'s `sect_cb` field;
//! the §4.6.3.3 sign-bit suffix follows the Huffman codeword on the
//! wire — one sign bit per non-zero coefficient, low-frequency-
//! first — and is exposed by
//! [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits) /
//! [`derive_sign_bits`](crate::spectral_codebook::derive_sign_bits)
//! and is *not* part of the Huffman codeword itself — this module's
//! `hcod10_encode` / `hcod10_decode` cover the codeword only.
//!
//! Codebook 6 shares Codebook 5's signed pair tuple universe
//! (Table 4.95 row 6 is identical to row 5 except for the `Codebook
//! listed in Table` column) but uses a different per-row Huffman
//! length tuning. Where Codebook 5 parks the single bit `0` at
//! index 40 and lets the four lattice corners reach a 13-bit
//! ceiling, Codebook 6 lifts the zero-tuple at index 40 to a 4-bit
//! `0b0000` and pulls the ceiling back to **11 bits**. Exactly four
//! rows reach the 11-bit ceiling: indices 0 (`0x7fe`), 8 (`0x7fd`),
//! 72 (`0x7ff`), and 80 (`0x7fc`) — the four `(±4, ±4)` corners of
//! the `9 × 9` signed pair lattice, the same four corner positions
//! Codebook 5 also pinned to its 13-bit ceiling. The shorter,
//! flatter codeword distribution makes Codebook 6 a better fit
//! for sections whose magnitude statistics put more weight in the
//! `(±1, ±1) .. (±3, ±3)` interior than Codebook 5's
//! more-zero-tuple-heavy target. The encoder chooses between the
//! two books per-section via `section_data()`'s `sect_cb` field;
//! the §4.6.3.3 sign bits remain inside the index for both books
//! because both are signed (`unsigned_cb = 0`).
//!
//! * The §4.6.3.3 index → n-tuple translation. That sits in
//!   [`crate::spectral_codebook::decode_index_to_tuple`] /
//!   [`crate::spectral_codebook::encode_tuple_to_index`].
//! * The ESC sequence (codebook 11 and the extension books 16..=31).
//!   That sits in [`crate::spectral_codebook::decode_esc_value`] /
//!   [`crate::spectral_codebook::encode_esc_value`].
//! * The §4.6.3 sign-bit suffix for unsigned codebooks. Codebook 1
//!   is *signed* so no sign bits follow the codeword; the
//!   [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits)
//!   path is exercised by unsigned codebooks (3, 4, 7..=11, 16..=31).
//! * The `spectral_data()` driver that loops over scalefactor bands
//!   and dispatches per-band onto the codebook chosen by
//!   `section_data()`. That driver will land once codebooks 2..=11
//!   are in place.

use alloc::{boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;
use crate::core_shim::bits::{BitReader, BitWriter};

use crate::{Error, Result};

// =============================================================================
// Table 4.A.2 — Spectrum Huffman Codebook 1
// =============================================================================
//
// 81 entries, indices 0..=80. Each row is `(length_in_bits,
// codeword)` with `codeword` right-aligned in a `u16` (MSB of the wire
// codeword at bit `length − 1`). Reproduced verbatim from ISO/IEC
// 14496-3:2001(E) §4.A.1 Table 4.A.2 (page 193).
//
// The codebook is a complete prefix code: Σᵢ 2^(11 − Lᵢ) = 2048 = 2¹¹.
// This is exhaustively verified at compile time by the
// `hcod1_is_complete` regression test (which walks every 11-bit
// prefix and asserts each maps to exactly one index).

/// Number of entries in Table 4.A.2 (`81`, indices `0..=80`).
pub const HCOD1_NUM_ENTRIES: usize = 81;

/// Maximum codeword length emitted by Table 4.A.2 (11 bits).
pub const HCOD1_MAX_LEN: u32 = 11;

/// Table 4.A.2 — `(length_in_bits, codeword)` per index `0..=80`.
///
/// Codewords are right-aligned within the `u16`. To emit one
/// bit-for-bit, write `codeword` as `length` bits MSB-first.
const HCOD1: [(u8, u16); HCOD1_NUM_ENTRIES] = [
    (11, 0x7f8), // 0
    (9, 0x1f1),  // 1
    (11, 0x7fd), // 2
    (10, 0x3f5), // 3
    (7, 0x68),   // 4
    (10, 0x3f0), // 5
    (11, 0x7f7), // 6
    (9, 0x1ec),  // 7
    (11, 0x7f5), // 8
    (10, 0x3f1), // 9
    (7, 0x72),   // 10
    (10, 0x3f4), // 11
    (7, 0x74),   // 12
    (5, 0x11),   // 13
    (7, 0x76),   // 14
    (9, 0x1eb),  // 15
    (7, 0x6c),   // 16
    (10, 0x3f6), // 17
    (11, 0x7fc), // 18
    (9, 0x1e1),  // 19
    (11, 0x7f1), // 20
    (9, 0x1f0),  // 21
    (7, 0x61),   // 22
    (9, 0x1f6),  // 23
    (11, 0x7f2), // 24
    (9, 0x1ea),  // 25
    (11, 0x7fb), // 26
    (9, 0x1f2),  // 27
    (7, 0x69),   // 28
    (9, 0x1ed),  // 29
    (7, 0x77),   // 30
    (5, 0x17),   // 31
    (7, 0x6f),   // 32
    (9, 0x1e6),  // 33
    (7, 0x64),   // 34
    (9, 0x1e5),  // 35
    (7, 0x67),   // 36
    (5, 0x15),   // 37
    (7, 0x62),   // 38
    (5, 0x12),   // 39
    (1, 0x000),  // 40 — zero-tuple, single bit `0`
    (5, 0x14),   // 41
    (7, 0x65),   // 42
    (5, 0x16),   // 43
    (7, 0x6d),   // 44
    (9, 0x1e9),  // 45
    (7, 0x63),   // 46
    (9, 0x1e4),  // 47
    (7, 0x6b),   // 48
    (5, 0x13),   // 49
    (7, 0x71),   // 50
    (9, 0x1e3),  // 51
    (7, 0x70),   // 52
    (9, 0x1f3),  // 53
    (11, 0x7fe), // 54
    (9, 0x1e7),  // 55
    (11, 0x7f3), // 56
    (9, 0x1ef),  // 57
    (7, 0x60),   // 58
    (9, 0x1ee),  // 59
    (11, 0x7f0), // 60
    (9, 0x1e2),  // 61
    (11, 0x7fa), // 62
    (10, 0x3f3), // 63
    (7, 0x6a),   // 64
    (9, 0x1e8),  // 65
    (7, 0x75),   // 66
    (5, 0x10),   // 67
    (7, 0x73),   // 68
    (9, 0x1f4),  // 69
    (7, 0x6e),   // 70
    (10, 0x3f7), // 71
    (11, 0x7f6), // 72
    (9, 0x1e0),  // 73
    (11, 0x7f9), // 74
    (10, 0x3f2), // 75
    (7, 0x66),   // 76
    (9, 0x1f5),  // 77
    (11, 0x7ff), // 78
    (9, 0x1f7),  // 79
    (11, 0x7f4), // 80
];

/// Encode a Codebook 1 codeword index (`0..=80`) to the wire Huffman
/// codeword from Table 4.A.2.
///
/// Returns `(length_in_bits, codeword)` with `codeword` right-aligned
/// in the `u16` (MSB at bit `length − 1`). Out-of-range `idx`
/// produces [`Error::SpectralCodebookIndexOutOfRange`]; the legal
/// range is `0..=80` (the 81-entry `3^4` enumeration of every legal
/// signed 4-tuple with each coefficient in `-1..=+1`).
///
/// The inverse of [`hcod1_decode`].
pub fn hcod1_encode(idx: u32) -> Result<(u8, u16)> {
    let entry = HCOD1
        .get(idx as usize)
        .ok_or(Error::SpectralCodebookIndexOutOfRange(1))?;
    Ok(*entry)
}

/// Decode one Codebook 1 Huffman codeword from `reader`, returning
/// the codeword index in `0..=80`.
///
/// The decoder is a straight prefix-match: read one bit at a time
/// (MSB-first), look it up in a flat 81-entry table. The table is
/// small (max codeword length 11 bits, 81 entries) so a single
/// linear scan per bit-extend is cheaper than the storage and
/// build-time cost of a multi-level lookup acceleration table.
/// Returns [`Error::UnexpectedEnd`] on reader underflow.
///
/// The codebook is a **complete** prefix code over 11 bits (Kraft
/// equality `Σᵢ 2^(11 − Lᵢ) = 2048 = 2¹¹`), so any 11-bit prefix
/// fully read from `reader` is guaranteed to match exactly one
/// entry — the bottom of the loop is unreachable when `reader`
/// produces 11 bits without underflowing. A purely defensive
/// `unreachable!()` guards the loop fall-through; it is verified
/// dead by the `hcod1_is_complete` regression test that exhaustively
/// walks all `2¹¹` 11-bit prefixes.
pub fn hcod1_decode(reader: &mut BitReader<'_>) -> Result<u32> {
    let mut acc: u32 = 0;
    for len in 1..=HCOD1_MAX_LEN {
        let bit = reader.read_u32(1).map_err(|_| Error::UnexpectedEnd)?;
        acc = (acc << 1) | bit;
        for (idx, &(entry_len, entry_cw)) in HCOD1.iter().enumerate() {
            if u32::from(entry_len) == len && u32::from(entry_cw) == acc {
                return Ok(idx as u32);
            }
        }
    }
    // Unreachable: HCOD1 is a complete 11-bit prefix code. The
    // `hcod1_is_complete` regression test verifies every 11-bit
    // prefix maps to exactly one entry.
    unreachable!("HCOD1 is a complete 11-bit prefix code; the 11-bit walk must match");
}

/// Write a Codebook 1 codeword to `writer` by index.
///
/// Convenience over `hcod1_encode` + manual `write_u32`. Returns
/// [`Error::SpectralCodebookIndexOutOfRange`] for `idx > 80`.
pub fn hcod1_write(writer: &mut BitWriter, idx: u32) -> Result<()> {
    let (len, cw) = hcod1_encode(idx)?;
    writer.write_u32(u32::from(cw), u32::from(len));
    Ok(())
}

// =============================================================================
// Table 4.A.3 — Spectrum Huffman Codebook 2
// =============================================================================
//
// 81 entries, indices 0..=80. Each row is `(length_in_bits,
// codeword)` with `codeword` right-aligned in a `u16` (MSB of the wire
// codeword at bit `length − 1`). Transcribed verbatim from ISO/IEC
// 14496-3:2001(E) §4.A.1 Table 4.A.3 (page 194).
//
// The codebook is a complete prefix code: Σᵢ 2^(9 − Lᵢ) = 512 = 2⁹.
// This is exhaustively verified by the `hcod2_is_complete` regression
// test (which walks every 9-bit prefix and asserts each maps to
// exactly one index).
//
// The signed-tuple universe is identical to Codebook 1's (3^4 = 81
// signed 4-tuples with each element in `-1..=+1`); the §4.6.3.3 index
// translation in [`crate::spectral_codebook`] is reused as-is.

/// Number of entries in Table 4.A.3 (`81`, indices `0..=80`).
pub const HCOD2_NUM_ENTRIES: usize = 81;

/// Maximum codeword length emitted by Table 4.A.3 (9 bits).
pub const HCOD2_MAX_LEN: u32 = 9;

/// Table 4.A.3 — `(length_in_bits, codeword)` per index `0..=80`.
///
/// Codewords are right-aligned within the `u16`. To emit one
/// bit-for-bit, write `codeword` as `length` bits MSB-first.
const HCOD2: [(u8, u16); HCOD2_NUM_ENTRIES] = [
    (9, 0x1f3), // 0
    (7, 0x6f),  // 1
    (9, 0x1fd), // 2
    (8, 0xeb),  // 3
    (6, 0x23),  // 4
    (8, 0xea),  // 5
    (9, 0x1f7), // 6
    (8, 0xe8),  // 7
    (9, 0x1fa), // 8
    (8, 0xf2),  // 9
    (6, 0x2d),  // 10
    (7, 0x70),  // 11
    (6, 0x20),  // 12
    (5, 0x06),  // 13
    (6, 0x2b),  // 14
    (7, 0x6e),  // 15
    (6, 0x28),  // 16
    (8, 0xe9),  // 17
    (9, 0x1f9), // 18
    (7, 0x66),  // 19
    (8, 0xf8),  // 20
    (8, 0xe7),  // 21
    (6, 0x1b),  // 22
    (8, 0xf1),  // 23
    (9, 0x1f4), // 24
    (7, 0x6b),  // 25
    (9, 0x1f5), // 26
    (8, 0xec),  // 27
    (6, 0x2a),  // 28
    (7, 0x6c),  // 29
    (6, 0x2c),  // 30
    (5, 0x0a),  // 31
    (6, 0x27),  // 32
    (7, 0x67),  // 33
    (6, 0x1a),  // 34
    (8, 0xf5),  // 35
    (6, 0x24),  // 36
    (5, 0x08),  // 37
    (6, 0x1f),  // 38
    (5, 0x09),  // 39
    (3, 0x000), // 40 — zero-tuple, 3-bit codeword `0`
    (5, 0x07),  // 41
    (6, 0x1d),  // 42
    (5, 0x0b),  // 43
    (6, 0x30),  // 44
    (8, 0xef),  // 45
    (6, 0x1c),  // 46
    (7, 0x64),  // 47
    (6, 0x1e),  // 48
    (5, 0x0c),  // 49
    (6, 0x29),  // 50
    (8, 0xf3),  // 51
    (6, 0x2f),  // 52
    (8, 0xf0),  // 53
    (9, 0x1fc), // 54
    (7, 0x71),  // 55
    (9, 0x1f2), // 56
    (8, 0xf4),  // 57
    (6, 0x21),  // 58
    (8, 0xe6),  // 59
    (8, 0xf7),  // 60
    (7, 0x68),  // 61
    (9, 0x1f8), // 62
    (8, 0xee),  // 63
    (6, 0x22),  // 64
    (7, 0x65),  // 65
    (6, 0x31),  // 66
    (4, 0x02),  // 67
    (6, 0x26),  // 68
    (8, 0xed),  // 69
    (6, 0x25),  // 70
    (7, 0x6a),  // 71
    (9, 0x1fb), // 72
    (7, 0x72),  // 73
    (9, 0x1fe), // 74
    (7, 0x69),  // 75
    (6, 0x2e),  // 76
    (8, 0xf6),  // 77
    (9, 0x1ff), // 78
    (7, 0x6d),  // 79
    (9, 0x1f6), // 80
];

/// Encode a Codebook 2 codeword index (`0..=80`) to the wire Huffman
/// codeword from Table 4.A.3.
///
/// Returns `(length_in_bits, codeword)` with `codeword` right-aligned
/// in the `u16` (MSB at bit `length − 1`). Out-of-range `idx`
/// produces [`Error::SpectralCodebookIndexOutOfRange`] carrying the
/// codebook number `2`; the legal range is `0..=80` (the 81-entry
/// `3^4` enumeration of every legal signed 4-tuple with each
/// coefficient in `-1..=+1` — the same universe as Codebook 1).
///
/// The inverse of [`hcod2_decode`].
pub fn hcod2_encode(idx: u32) -> Result<(u8, u16)> {
    let entry = HCOD2
        .get(idx as usize)
        .ok_or(Error::SpectralCodebookIndexOutOfRange(2))?;
    Ok(*entry)
}

/// Decode one Codebook 2 Huffman codeword from `reader`, returning
/// the codeword index in `0..=80`.
///
/// The decoder is a straight prefix-match: read one bit at a time
/// (MSB-first), look it up in a flat 81-entry table. The table is
/// small (max codeword length 9 bits, 81 entries) so a single
/// linear scan per bit-extend is cheaper than the storage and
/// build-time cost of a multi-level lookup acceleration table.
/// Returns [`Error::UnexpectedEnd`] on reader underflow.
///
/// The codebook is a **complete** prefix code over 9 bits (Kraft
/// equality `Σᵢ 2^(9 − Lᵢ) = 512 = 2⁹`), so any 9-bit prefix fully
/// read from `reader` is guaranteed to match exactly one entry — the
/// bottom of the loop is unreachable when `reader` produces 9 bits
/// without underflowing. A purely defensive `unreachable!()` guards
/// the loop fall-through; it is verified dead by the
/// `hcod2_is_complete` regression test that exhaustively walks all
/// `2⁹` 9-bit prefixes.
pub fn hcod2_decode(reader: &mut BitReader<'_>) -> Result<u32> {
    let mut acc: u32 = 0;
    for len in 1..=HCOD2_MAX_LEN {
        let bit = reader.read_u32(1).map_err(|_| Error::UnexpectedEnd)?;
        acc = (acc << 1) | bit;
        for (idx, &(entry_len, entry_cw)) in HCOD2.iter().enumerate() {
            if u32::from(entry_len) == len && u32::from(entry_cw) == acc {
                return Ok(idx as u32);
            }
        }
    }
    // Unreachable: HCOD2 is a complete 9-bit prefix code. The
    // `hcod2_is_complete` regression test verifies every 9-bit
    // prefix maps to exactly one entry.
    unreachable!("HCOD2 is a complete 9-bit prefix code; the 9-bit walk must match");
}

/// Write a Codebook 2 codeword to `writer` by index.
///
/// Convenience over `hcod2_encode` + manual `write_u32`. Returns
/// [`Error::SpectralCodebookIndexOutOfRange`] for `idx > 80`.
pub fn hcod2_write(writer: &mut BitWriter, idx: u32) -> Result<()> {
    let (len, cw) = hcod2_encode(idx)?;
    writer.write_u32(u32::from(cw), u32::from(len));
    Ok(())
}

// =============================================================================
// Table 4.A.4 — Spectrum Huffman Codebook 3
// =============================================================================
//
// 81 entries, indices 0..=80. Each row is `(length_in_bits,
// codeword)` with `codeword` right-aligned in a `u16` (MSB of the
// wire codeword at bit `length − 1`). Transcribed verbatim from
// ISO/IEC 14496-3:2009(E) §4.A.1 Table 4.A.4.
//
// The codebook is a complete prefix code: Σᵢ 2^(16 − Lᵢ) = 65536 = 2¹⁶.
// This is exhaustively verified by the `hcod3_is_complete` regression
// test (which walks every 16-bit prefix and asserts each maps to
// exactly one index).
//
// Codebook 3 is the first *unsigned* spectrum book: each tuple
// coefficient is a non-negative magnitude in `0..=LAV = 0..=2`, and
// the §4.6.3.3 sign-bit suffix carries the sign of each non-zero
// coefficient outside the Huffman codeword. The §4.6.3.3 index ↔
// 4-tuple translation lives in
// [`crate::spectral_codebook::decode_index_to_tuple`] /
// [`crate::spectral_codebook::encode_tuple_to_index`]; the sign-bit
// suffix lives in
// [`crate::spectral_codebook::apply_sign_bits`] /
// [`crate::spectral_codebook::derive_sign_bits`].

/// Number of entries in Table 4.A.4 (`81`, indices `0..=80`).
pub const HCOD3_NUM_ENTRIES: usize = 81;

/// Maximum codeword length emitted by Table 4.A.4 (16 bits).
pub const HCOD3_MAX_LEN: u32 = 16;

/// Table 4.A.4 — `(length_in_bits, codeword)` per index `0..=80`.
///
/// Codewords are right-aligned within the `u16`. To emit one
/// bit-for-bit, write `codeword` as `length` bits MSB-first.
const HCOD3: [(u8, u16); HCOD3_NUM_ENTRIES] = [
    (1, 0x0000),  // 0 — zero-tuple, single bit `0`
    (4, 0x0009),  // 1
    (8, 0x00ef),  // 2
    (4, 0x000b),  // 3
    (5, 0x0019),  // 4
    (8, 0x00f0),  // 5
    (9, 0x01eb),  // 6
    (9, 0x01e6),  // 7
    (10, 0x03f2), // 8
    (4, 0x000a),  // 9
    (6, 0x0035),  // 10
    (9, 0x01ef),  // 11
    (6, 0x0034),  // 12
    (6, 0x0037),  // 13
    (9, 0x01e9),  // 14
    (9, 0x01ed),  // 15
    (9, 0x01e7),  // 16
    (10, 0x03f3), // 17
    (9, 0x01ee),  // 18
    (10, 0x03ed), // 19
    (13, 0x1ffa), // 20
    (9, 0x01ec),  // 21
    (9, 0x01f2),  // 22
    (11, 0x07f9), // 23
    (11, 0x07f8), // 24
    (10, 0x03f8), // 25
    (12, 0x0ff8), // 26
    (4, 0x0008),  // 27
    (6, 0x0038),  // 28
    (10, 0x03f6), // 29
    (6, 0x0036),  // 30
    (7, 0x0075),  // 31
    (10, 0x03f1), // 32
    (10, 0x03eb), // 33
    (10, 0x03ec), // 34
    (12, 0x0ff4), // 35
    (5, 0x0018),  // 36
    (7, 0x0076),  // 37
    (11, 0x07f4), // 38
    (6, 0x0039),  // 39
    (7, 0x0074),  // 40
    (10, 0x03ef), // 41
    (9, 0x01f3),  // 42
    (9, 0x01f4),  // 43
    (11, 0x07f6), // 44
    (9, 0x01e8),  // 45
    (10, 0x03ea), // 46
    (13, 0x1ffc), // 47
    (8, 0x00f2),  // 48
    (9, 0x01f1),  // 49
    (12, 0x0ffb), // 50
    (10, 0x03f5), // 51
    (11, 0x07f3), // 52
    (12, 0x0ffc), // 53
    (8, 0x00ee),  // 54
    (10, 0x03f7), // 55
    (15, 0x7ffe), // 56
    (9, 0x01f0),  // 57
    (11, 0x07f5), // 58
    (15, 0x7ffd), // 59
    (13, 0x1ffb), // 60
    (14, 0x3ffa), // 61
    (16, 0xffff), // 62
    (8, 0x00f1),  // 63
    (10, 0x03f0), // 64
    (14, 0x3ffc), // 65
    (9, 0x01ea),  // 66
    (10, 0x03ee), // 67
    (14, 0x3ffb), // 68
    (12, 0x0ff6), // 69
    (12, 0x0ffa), // 70
    (15, 0x7ffc), // 71
    (11, 0x07f2), // 72
    (12, 0x0ff5), // 73
    (16, 0xfffe), // 74
    (10, 0x03f4), // 75
    (11, 0x07f7), // 76
    (15, 0x7ffb), // 77
    (12, 0x0ff7), // 78
    (12, 0x0ff9), // 79
    (15, 0x7ffa), // 80
];

/// Encode a Codebook 3 codeword index (`0..=80`) to the wire Huffman
/// codeword from Table 4.A.4.
///
/// Returns `(length_in_bits, codeword)` with `codeword` right-aligned
/// in the `u16` (MSB at bit `length − 1`). Out-of-range `idx`
/// produces [`Error::SpectralCodebookIndexOutOfRange`] carrying the
/// codebook number `3`; the legal range is `0..=80` (the 81-entry
/// `3^4` enumeration of every legal unsigned 4-tuple with each
/// coefficient in `0..=LAV = 0..=2`).
///
/// The inverse of [`hcod3_decode`]. The sign-bit suffix for each
/// non-zero coefficient is *not* part of the returned codeword — the
/// caller emits sign bits separately per
/// [`crate::spectral_codebook::derive_sign_bits`].
pub fn hcod3_encode(idx: u32) -> Result<(u8, u16)> {
    let entry = HCOD3
        .get(idx as usize)
        .ok_or(Error::SpectralCodebookIndexOutOfRange(3))?;
    Ok(*entry)
}

/// Decode one Codebook 3 Huffman codeword from `reader`, returning
/// the codeword index in `0..=80`.
///
/// The decoder is a straight prefix-match: read one bit at a time
/// (MSB-first), look it up in a flat 81-entry table. The table is
/// small (max codeword length 16 bits, 81 entries) so a single
/// linear scan per bit-extend is cheaper than the storage and
/// build-time cost of a multi-level lookup acceleration table.
/// Returns [`Error::UnexpectedEnd`] on reader underflow.
///
/// The codebook is a **complete** prefix code over 16 bits (Kraft
/// equality `Σᵢ 2^(16 − Lᵢ) = 65536 = 2¹⁶`), so any 16-bit prefix
/// fully read from `reader` is guaranteed to match exactly one
/// entry — the bottom of the loop is unreachable when `reader`
/// produces 16 bits without underflowing. A purely defensive
/// `unreachable!()` guards the loop fall-through; it is verified
/// dead by the `hcod3_is_complete` regression test that exhaustively
/// walks all `2¹⁶` 16-bit prefixes.
///
/// The sign-bit suffix for non-zero coefficients is *not* consumed
/// here — the caller pairs the returned index with the §4.6.3.3
/// translation and then reads exactly one sign bit per non-zero
/// coefficient in low-frequency-first order.
pub fn hcod3_decode(reader: &mut BitReader<'_>) -> Result<u32> {
    let mut acc: u32 = 0;
    for len in 1..=HCOD3_MAX_LEN {
        let bit = reader.read_u32(1).map_err(|_| Error::UnexpectedEnd)?;
        acc = (acc << 1) | bit;
        for (idx, &(entry_len, entry_cw)) in HCOD3.iter().enumerate() {
            if u32::from(entry_len) == len && u32::from(entry_cw) == acc {
                return Ok(idx as u32);
            }
        }
    }
    // Unreachable: HCOD3 is a complete 16-bit prefix code. The
    // `hcod3_is_complete` regression test verifies every 16-bit
    // prefix maps to exactly one entry.
    unreachable!("HCOD3 is a complete 16-bit prefix code; the 16-bit walk must match");
}

/// Write a Codebook 3 codeword to `writer` by index.
///
/// Convenience over `hcod3_encode` + manual `write_u32`. Returns
/// [`Error::SpectralCodebookIndexOutOfRange`] for `idx > 80`. The
/// caller is responsible for emitting the §4.6.3.3 sign bits for
/// every non-zero coefficient after this call.
pub fn hcod3_write(writer: &mut BitWriter, idx: u32) -> Result<()> {
    let (len, cw) = hcod3_encode(idx)?;
    writer.write_u32(u32::from(cw), u32::from(len));
    Ok(())
}

// =============================================================================
// Table 4.A.5 — Spectrum Huffman Codebook 4
// =============================================================================
//
// 81 entries, indices 0..=80. Each row is `(length_in_bits,
// codeword)` with `codeword` right-aligned in a `u16` (MSB of the
// wire codeword at bit `length − 1`). Transcribed verbatim from
// ISO/IEC 14496-3:2001(E) §4.A.1 Table 4.A.5.
//
// The codebook is a complete prefix code: Σᵢ 2^(12 − Lᵢ) = 4096 = 2¹².
// This is exhaustively verified by the `hcod4_is_complete` regression
// test (which walks every 12-bit prefix and asserts each maps to
// exactly one index).
//
// Codebook 4 shares Codebook 3's unsigned dim-4 LAV-2 tuple universe
// (Table 4.95 row 4 = row 3 except for the source-table column);
// the §4.6.3.3 index ↔ 4-tuple translation in
// [`crate::spectral_codebook`] is reused as-is. The §4.6.3.3 sign-bit
// suffix lives in [`crate::spectral_codebook::apply_sign_bits`] /
// [`crate::spectral_codebook::derive_sign_bits`].

/// Number of entries in Table 4.A.5 (`81`, indices `0..=80`).
pub const HCOD4_NUM_ENTRIES: usize = 81;

/// Maximum codeword length emitted by Table 4.A.5 (12 bits).
pub const HCOD4_MAX_LEN: u32 = 12;

/// Table 4.A.5 — `(length_in_bits, codeword)` per index `0..=80`.
///
/// Codewords are right-aligned within the `u16`. To emit one
/// bit-for-bit, write `codeword` as `length` bits MSB-first.
const HCOD4: [(u8, u16); HCOD4_NUM_ENTRIES] = [
    (4, 0x007),  // 0
    (5, 0x016),  // 1
    (8, 0x0f6),  // 2
    (5, 0x018),  // 3
    (4, 0x008),  // 4
    (8, 0x0ef),  // 5
    (9, 0x1ef),  // 6
    (8, 0x0f3),  // 7
    (11, 0x7f8), // 8
    (5, 0x019),  // 9
    (5, 0x017),  // 10
    (8, 0x0ed),  // 11
    (5, 0x015),  // 12
    (4, 0x001),  // 13
    (8, 0x0e2),  // 14
    (8, 0x0f0),  // 15
    (7, 0x070),  // 16
    (10, 0x3f0), // 17
    (9, 0x1ee),  // 18
    (8, 0x0f1),  // 19
    (11, 0x7fa), // 20
    (8, 0x0ee),  // 21
    (8, 0x0e4),  // 22
    (10, 0x3f2), // 23
    (11, 0x7f6), // 24
    (10, 0x3ef), // 25
    (11, 0x7fd), // 26
    (4, 0x005),  // 27
    (5, 0x014),  // 28
    (8, 0x0f2),  // 29
    (4, 0x009),  // 30
    (4, 0x004),  // 31
    (8, 0x0e5),  // 32
    (8, 0x0f4),  // 33
    (8, 0x0e8),  // 34
    (10, 0x3f4), // 35
    (4, 0x006),  // 36
    (4, 0x002),  // 37
    (8, 0x0e7),  // 38
    (4, 0x003),  // 39
    (4, 0x000),  // 40 — shortest codeword in Codebook 4
    (7, 0x06b),  // 41
    (8, 0x0e3),  // 42
    (7, 0x069),  // 43
    (9, 0x1f3),  // 44
    (8, 0x0eb),  // 45
    (8, 0x0e6),  // 46
    (10, 0x3f6), // 47
    (7, 0x06e),  // 48
    (7, 0x06a),  // 49
    (9, 0x1f4),  // 50
    (10, 0x3ec), // 51
    (9, 0x1f0),  // 52
    (10, 0x3f9), // 53
    (8, 0x0f5),  // 54
    (8, 0x0ec),  // 55
    (11, 0x7fb), // 56
    (8, 0x0ea),  // 57
    (7, 0x06f),  // 58
    (10, 0x3f7), // 59
    (11, 0x7f9), // 60
    (10, 0x3f3), // 61
    (12, 0xfff), // 62
    (8, 0x0e9),  // 63
    (7, 0x06d),  // 64
    (10, 0x3f8), // 65
    (7, 0x06c),  // 66
    (7, 0x068),  // 67
    (9, 0x1f5),  // 68
    (10, 0x3ee), // 69
    (9, 0x1f2),  // 70
    (11, 0x7f4), // 71
    (11, 0x7f7), // 72
    (10, 0x3f1), // 73
    (12, 0xffe), // 74
    (10, 0x3ed), // 75
    (9, 0x1f1),  // 76
    (11, 0x7f5), // 77
    (11, 0x7fe), // 78
    (10, 0x3f5), // 79
    (11, 0x7fc), // 80
];

/// Encode a Codebook 4 codeword index (`0..=80`) to the wire Huffman
/// codeword from Table 4.A.5.
///
/// Returns `(length_in_bits, codeword)` with `codeword` right-aligned
/// in the `u16` (MSB at bit `length − 1`). Out-of-range `idx`
/// produces [`Error::SpectralCodebookIndexOutOfRange`] carrying the
/// codebook number `4`; the legal range is `0..=80` (the 81-entry
/// `3^4` enumeration of every legal unsigned 4-tuple with each
/// coefficient in `0..=LAV = 0..=2` — the same universe as Codebook
/// 3).
///
/// The inverse of [`hcod4_decode`]. The sign-bit suffix for each
/// non-zero coefficient is *not* part of the returned codeword — the
/// caller emits sign bits separately per
/// [`crate::spectral_codebook::derive_sign_bits`].
pub fn hcod4_encode(idx: u32) -> Result<(u8, u16)> {
    let entry = HCOD4
        .get(idx as usize)
        .ok_or(Error::SpectralCodebookIndexOutOfRange(4))?;
    Ok(*entry)
}

/// Decode one Codebook 4 Huffman codeword from `reader`, returning
/// the codeword index in `0..=80`.
///
/// The decoder is a straight prefix-match: read one bit at a time
/// (MSB-first), look it up in a flat 81-entry table. The table is
/// small (max codeword length 12 bits, 81 entries) so a single
/// linear scan per bit-extend is cheaper than the storage and
/// build-time cost of a multi-level lookup acceleration table.
/// Returns [`Error::UnexpectedEnd`] on reader underflow.
///
/// The codebook is a **complete** prefix code over 12 bits (Kraft
/// equality `Σᵢ 2^(12 − Lᵢ) = 4096 = 2¹²`), so any 12-bit prefix
/// fully read from `reader` is guaranteed to match exactly one
/// entry — the bottom of the loop is unreachable when `reader`
/// produces 12 bits without underflowing. A purely defensive
/// `unreachable!()` guards the loop fall-through; it is verified
/// dead by the `hcod4_is_complete` regression test that exhaustively
/// walks all `2¹²` 12-bit prefixes.
///
/// The sign-bit suffix for non-zero coefficients is *not* consumed
/// here — the caller pairs the returned index with the §4.6.3.3
/// translation and then reads exactly one sign bit per non-zero
/// coefficient in low-frequency-first order.
pub fn hcod4_decode(reader: &mut BitReader<'_>) -> Result<u32> {
    let mut acc: u32 = 0;
    for len in 1..=HCOD4_MAX_LEN {
        let bit = reader.read_u32(1).map_err(|_| Error::UnexpectedEnd)?;
        acc = (acc << 1) | bit;
        for (idx, &(entry_len, entry_cw)) in HCOD4.iter().enumerate() {
            if u32::from(entry_len) == len && u32::from(entry_cw) == acc {
                return Ok(idx as u32);
            }
        }
    }
    // Unreachable: HCOD4 is a complete 12-bit prefix code. The
    // `hcod4_is_complete` regression test verifies every 12-bit
    // prefix maps to exactly one entry.
    unreachable!("HCOD4 is a complete 12-bit prefix code; the 12-bit walk must match");
}

/// Write a Codebook 4 codeword to `writer` by index.
///
/// Convenience over `hcod4_encode` + manual `write_u32`. Returns
/// [`Error::SpectralCodebookIndexOutOfRange`] for `idx > 80`. The
/// caller is responsible for emitting the §4.6.3.3 sign bits for
/// every non-zero coefficient after this call.
pub fn hcod4_write(writer: &mut BitWriter, idx: u32) -> Result<()> {
    let (len, cw) = hcod4_encode(idx)?;
    writer.write_u32(u32::from(cw), u32::from(len));
    Ok(())
}

// =============================================================================
// Table 4.A.6 — Spectrum Huffman Codebook 5
// =============================================================================
//
// 81 entries, indices 0..=80. Each row is `(length_in_bits,
// codeword)` with `codeword` right-aligned in a `u16` (MSB of the
// wire codeword at bit `length − 1`). Transcribed verbatim from
// ISO/IEC 14496-3:2001(E) §4.A.1 Table 4.A.6.
//
// The codebook is a complete prefix code: Σᵢ 2^(13 − Lᵢ) = 8192 = 2¹³.
// This is exhaustively verified by the `hcod5_is_complete` regression
// test (which walks every 13-bit prefix and asserts each maps to
// exactly one index).
//
// Codebook 5 is the first **pair** spectrum book (Table 4.95 row 5:
// `unsigned_cb = 0`, `dim = 2`, `LAV = 4`). Per §4.6.3.3 the
// index↔tuple translation evaluates `idx = (y + LAV) * 9 + (z + LAV)`
// so the signed pair lattice spans `(-4, -4) .. (+4, +4)` and the
// zero-tuple `(0, 0)` lands at the centre row index 40. The
// [`crate::spectral_codebook`] §4.6.3.3 dispatcher already handles
// the dim=2 path; this module owns only the codeword wire layer.
// Because Codebook 5 is signed, no sign-bit suffix follows the
// codeword on the wire — the index alone fully specifies the
// signed pair.

/// Number of entries in Table 4.A.6 (`81`, indices `0..=80`).
pub const HCOD5_NUM_ENTRIES: usize = 81;

/// Maximum codeword length emitted by Table 4.A.6 (13 bits).
pub const HCOD5_MAX_LEN: u32 = 13;

/// Table 4.A.6 — `(length_in_bits, codeword)` per index `0..=80`.
///
/// Codewords are right-aligned within the `u16`. To emit one
/// bit-for-bit, write `codeword` as `length` bits MSB-first.
const HCOD5: [(u8, u16); HCOD5_NUM_ENTRIES] = [
    (13, 0x1fff), // 0  — (y, z) = (-4, -4); one of the four 13-bit corners
    (12, 0xff7),  // 1
    (11, 0x7f4),  // 2
    (11, 0x7e8),  // 3
    (10, 0x3f1),  // 4
    (11, 0x7ee),  // 5
    (11, 0x7f9),  // 6
    (12, 0xff8),  // 7
    (13, 0x1ffd), // 8  — (y, z) = (-4, +4); 13-bit corner
    (12, 0xffd),  // 9
    (11, 0x7f1),  // 10
    (10, 0x3e8),  // 11
    (9, 0x1e8),   // 12
    (8, 0xf0),    // 13
    (9, 0x1ec),   // 14
    (10, 0x3ee),  // 15
    (11, 0x7f2),  // 16
    (12, 0xffa),  // 17
    (12, 0xff4),  // 18
    (10, 0x3ef),  // 19
    (9, 0x1f2),   // 20
    (8, 0xe8),    // 21
    (7, 0x70),    // 22
    (8, 0xec),    // 23
    (9, 0x1f0),   // 24
    (10, 0x3ea),  // 25
    (11, 0x7f3),  // 26
    (11, 0x7eb),  // 27
    (9, 0x1eb),   // 28
    (8, 0xea),    // 29
    (5, 0x1a),    // 30
    (4, 0x8),     // 31
    (5, 0x19),    // 32
    (8, 0xee),    // 33
    (9, 0x1ef),   // 34
    (11, 0x7ed),  // 35
    (10, 0x3f0),  // 36
    (8, 0xf2),    // 37
    (7, 0x73),    // 38
    (4, 0xb),     // 39
    (1, 0x0),     // 40 — (y, z) = (0, 0); single-bit zero codeword
    (4, 0xa),     // 41
    (7, 0x71),    // 42
    (8, 0xf3),    // 43
    (11, 0x7e9),  // 44
    (11, 0x7ef),  // 45
    (9, 0x1ee),   // 46
    (8, 0xef),    // 47
    (5, 0x18),    // 48
    (4, 0x9),     // 49
    (5, 0x1b),    // 50
    (8, 0xeb),    // 51
    (9, 0x1e9),   // 52
    (11, 0x7ec),  // 53
    (11, 0x7f6),  // 54
    (10, 0x3eb),  // 55
    (9, 0x1f3),   // 56
    (8, 0xed),    // 57
    (7, 0x72),    // 58
    (8, 0xe9),    // 59
    (9, 0x1f1),   // 60
    (10, 0x3ed),  // 61
    (11, 0x7f7),  // 62
    (12, 0xff6),  // 63
    (11, 0x7f0),  // 64
    (10, 0x3e9),  // 65
    (9, 0x1ed),   // 66
    (8, 0xf1),    // 67
    (9, 0x1ea),   // 68
    (10, 0x3ec),  // 69
    (11, 0x7f8),  // 70
    (12, 0xff9),  // 71
    (13, 0x1ffc), // 72 — (y, z) = (+4, -4); 13-bit corner
    (12, 0xffc),  // 73
    (12, 0xff5),  // 74
    (11, 0x7ea),  // 75
    (10, 0x3f3),  // 76
    (10, 0x3f2),  // 77
    (11, 0x7f5),  // 78
    (12, 0xffb),  // 79
    (13, 0x1ffe), // 80 — (y, z) = (+4, +4); 13-bit corner
];

/// Encode a Codebook 5 codeword index (`0..=80`) to the wire Huffman
/// codeword from Table 4.A.6.
///
/// Returns `(length_in_bits, codeword)` with `codeword` right-aligned
/// in the `u16` (MSB at bit `length − 1`). Out-of-range `idx`
/// produces [`Error::SpectralCodebookIndexOutOfRange`] carrying the
/// codebook number `5`; the legal range is `0..=80` (the 81-entry
/// `9^2` enumeration of every legal signed 2-tuple with each
/// coefficient in `-LAV..=+LAV = -4..=+4`).
///
/// The inverse of [`hcod5_decode`]. Because Codebook 5 is signed,
/// no sign-bit suffix follows the codeword on the wire — the
/// `offset = LAV = 4` shift inside the §4.6.3.3 translation already
/// encodes every coefficient's sign into the index.
pub fn hcod5_encode(idx: u32) -> Result<(u8, u16)> {
    let entry = HCOD5
        .get(idx as usize)
        .ok_or(Error::SpectralCodebookIndexOutOfRange(5))?;
    Ok(*entry)
}

/// Decode one Codebook 5 Huffman codeword from `reader`, returning
/// the codeword index in `0..=80`.
///
/// The decoder is a straight prefix-match: read one bit at a time
/// (MSB-first), look it up in a flat 81-entry table. The table is
/// small (max codeword length 13 bits, 81 entries) so a single
/// linear scan per bit-extend is cheaper than the storage and
/// build-time cost of a multi-level lookup acceleration table.
/// Returns [`Error::UnexpectedEnd`] on reader underflow.
///
/// The codebook is a **complete** prefix code over 13 bits (Kraft
/// equality `Σᵢ 2^(13 − Lᵢ) = 8192 = 2¹³`), so any 13-bit prefix
/// fully read from `reader` is guaranteed to match exactly one
/// entry — the bottom of the loop is unreachable when `reader`
/// produces 13 bits without underflowing. A purely defensive
/// `unreachable!()` guards the loop fall-through; it is verified
/// dead by the `hcod5_is_complete` regression test that exhaustively
/// walks all `2¹³` 13-bit prefixes.
///
/// No sign-bit suffix is read here — Codebook 5 is signed, so every
/// coefficient's sign is already baked into the index via the
/// `offset = LAV = 4` §4.6.3.3 polynomial.
pub fn hcod5_decode(reader: &mut BitReader<'_>) -> Result<u32> {
    let mut acc: u32 = 0;
    for len in 1..=HCOD5_MAX_LEN {
        let bit = reader.read_u32(1).map_err(|_| Error::UnexpectedEnd)?;
        acc = (acc << 1) | bit;
        for (idx, &(entry_len, entry_cw)) in HCOD5.iter().enumerate() {
            if u32::from(entry_len) == len && u32::from(entry_cw) == acc {
                return Ok(idx as u32);
            }
        }
    }
    // Unreachable: HCOD5 is a complete 13-bit prefix code. The
    // `hcod5_is_complete` regression test verifies every 13-bit
    // prefix maps to exactly one entry.
    unreachable!("HCOD5 is a complete 13-bit prefix code; the 13-bit walk must match");
}

/// Write a Codebook 5 codeword to `writer` by index.
///
/// Convenience over `hcod5_encode` + manual `write_u32`. Returns
/// [`Error::SpectralCodebookIndexOutOfRange`] for `idx > 80`. No
/// sign bits follow on the wire (Codebook 5 is signed).
pub fn hcod5_write(writer: &mut BitWriter, idx: u32) -> Result<()> {
    let (len, cw) = hcod5_encode(idx)?;
    writer.write_u32(u32::from(cw), u32::from(len));
    Ok(())
}

// =============================================================================
// Table 4.A.7 — Spectrum Huffman Codebook 6
// =============================================================================
//
// 81 entries, indices 0..=80. Each row is `(length_in_bits,
// codeword)` with `codeword` right-aligned in a `u16` (MSB of the wire
// codeword at bit `length − 1`). Transcribed verbatim from ISO/IEC
// 14496-3:2001(E) §4.A.1 Table 4.A.7.
//
// The codebook is a complete prefix code: Σᵢ 2^(11 − Lᵢ) = 2048 = 2¹¹.
// This is exhaustively verified by the `hcod6_is_complete` regression
// test (which walks every 11-bit prefix and asserts each maps to
// exactly one index).
//
// Codebook 6 is the second signed pair spectrum book (Table 4.95 row 6:
// `unsigned_cb = 0`, `dim = 2`, `LAV = 4` → `9^2 = 81` entries, each
// coefficient in `-4..=+4`). The §4.6.3.3 polynomial places the
// zero-tuple `(0, 0)` at the centre of the index range (index 40);
// the four `(±4, ±4)` lattice corners sit at indices 0, 8, 72, 80.
// Because Codebook 6 is signed, no sign-bit suffix follows the
// codeword on the wire.

/// Number of entries in Table 4.A.7 (`81`, indices `0..=80`).
pub const HCOD6_NUM_ENTRIES: usize = 81;

/// Maximum codeword length emitted by Table 4.A.7 (11 bits).
pub const HCOD6_MAX_LEN: u32 = 11;

/// Table 4.A.7 — `(length_in_bits, codeword)` per index `0..=80`.
///
/// Codewords are right-aligned within the `u16`. To emit one
/// bit-for-bit, write `codeword` as `length` bits MSB-first.
const HCOD6: [(u8, u16); HCOD6_NUM_ENTRIES] = [
    (11, 0x7fe), // 0  — (y, z) = (-4, -4)
    (10, 0x3fd), // 1
    (9, 0x1f1),  // 2
    (9, 0x1eb),  // 3
    (9, 0x1f4),  // 4
    (9, 0x1ea),  // 5
    (9, 0x1f0),  // 6
    (10, 0x3fc), // 7
    (11, 0x7fd), // 8  — (y, z) = (-4, +4)
    (10, 0x3f6), // 9
    (9, 0x1e5),  // 10
    (8, 0xea),   // 11
    (7, 0x6c),   // 12
    (7, 0x71),   // 13
    (7, 0x68),   // 14
    (8, 0xf0),   // 15
    (9, 0x1e6),  // 16
    (10, 0x3f7), // 17
    (9, 0x1f3),  // 18
    (8, 0xef),   // 19
    (6, 0x32),   // 20
    (6, 0x27),   // 21
    (6, 0x28),   // 22
    (6, 0x26),   // 23
    (6, 0x31),   // 24
    (8, 0xeb),   // 25
    (9, 0x1f7),  // 26
    (9, 0x1e8),  // 27
    (7, 0x6f),   // 28
    (6, 0x2e),   // 29
    (4, 0x8),    // 30
    (4, 0x4),    // 31
    (4, 0x6),    // 32
    (6, 0x29),   // 33
    (7, 0x6b),   // 34
    (9, 0x1ee),  // 35
    (9, 0x1ef),  // 36
    (7, 0x72),   // 37
    (6, 0x2d),   // 38
    (4, 0x2),    // 39
    (4, 0x0),    // 40 — zero-tuple (y, z) = (0, 0), 4-bit `0b0000`
    (4, 0x3),    // 41
    (6, 0x2f),   // 42
    (7, 0x73),   // 43
    (9, 0x1fa),  // 44
    (9, 0x1e7),  // 45
    (7, 0x6e),   // 46
    (6, 0x2b),   // 47
    (4, 0x7),    // 48
    (4, 0x1),    // 49
    (4, 0x5),    // 50
    (6, 0x2c),   // 51
    (7, 0x6d),   // 52
    (9, 0x1ec),  // 53
    (9, 0x1f9),  // 54
    (8, 0xee),   // 55
    (6, 0x30),   // 56
    (6, 0x24),   // 57
    (6, 0x2a),   // 58
    (6, 0x25),   // 59
    (6, 0x33),   // 60
    (8, 0xec),   // 61
    (9, 0x1f2),  // 62
    (10, 0x3f8), // 63
    (9, 0x1e4),  // 64
    (8, 0xed),   // 65
    (7, 0x6a),   // 66
    (7, 0x70),   // 67
    (7, 0x69),   // 68
    (7, 0x74),   // 69
    (8, 0xf1),   // 70
    (10, 0x3fa), // 71
    (11, 0x7ff), // 72 — (y, z) = (+4, -4)
    (10, 0x3f9), // 73
    (9, 0x1f6),  // 74
    (9, 0x1ed),  // 75
    (9, 0x1f8),  // 76
    (9, 0x1e9),  // 77
    (9, 0x1f5),  // 78
    (10, 0x3fb), // 79
    (11, 0x7fc), // 80 — (y, z) = (+4, +4)
];

/// Encode a Codebook 6 codeword index (`0..=80`) to the wire Huffman
/// codeword from Table 4.A.7.
///
/// Returns `(length_in_bits, codeword)` with `codeword` right-aligned
/// in the `u16` (MSB at bit `length − 1`). Out-of-range `idx`
/// produces [`Error::SpectralCodebookIndexOutOfRange`]; the legal
/// range is `0..=80` (the 81-entry `9^2` enumeration of every legal
/// signed pair with each coefficient in `-4..=+4`).
///
/// The inverse of [`hcod6_decode`]. Because Codebook 6 is signed,
/// each tuple coefficient's sign is already encoded in the index via
/// the §4.6.3.3 `offset = LAV = 4` shift — no sign-bit suffix is
/// emitted after the codeword.
pub fn hcod6_encode(idx: u32) -> Result<(u8, u16)> {
    let entry = HCOD6
        .get(idx as usize)
        .ok_or(Error::SpectralCodebookIndexOutOfRange(6))?;
    Ok(*entry)
}

/// Decode one Codebook 6 Huffman codeword from `reader`, returning
/// the codeword index in `0..=80`.
///
/// The decoder is a straight prefix-match: read one bit at a time
/// (MSB-first), look it up in a flat 81-entry table. The table is
/// small (max codeword length 11 bits, 81 entries) so a single
/// linear scan per bit-extend is cheaper than the storage and
/// build-time cost of a multi-level lookup acceleration table.
/// Returns [`Error::UnexpectedEnd`] on reader underflow.
///
/// The codebook is a **complete** prefix code over 11 bits (Kraft
/// equality `Σᵢ 2^(11 − Lᵢ) = 2048 = 2¹¹`), so any 11-bit prefix
/// fully read from `reader` is guaranteed to match exactly one
/// entry — the bottom of the loop is unreachable when `reader`
/// produces 11 bits without underflowing. A purely defensive
/// `unreachable!()` guards the loop fall-through; it is verified
/// dead by the `hcod6_is_complete` regression test that exhaustively
/// walks all `2¹¹` 11-bit prefixes.
///
/// No sign-bit suffix is read here — Codebook 6 is signed, so every
/// `(y, z)` pair carries its sign inside the §4.6.3.3 index via the
/// `offset = LAV = 4` shift.
pub fn hcod6_decode(reader: &mut BitReader<'_>) -> Result<u32> {
    let mut acc: u32 = 0;
    for len in 1..=HCOD6_MAX_LEN {
        let bit = reader.read_u32(1).map_err(|_| Error::UnexpectedEnd)?;
        acc = (acc << 1) | bit;
        for (idx, &(entry_len, entry_cw)) in HCOD6.iter().enumerate() {
            if u32::from(entry_len) == len && u32::from(entry_cw) == acc {
                return Ok(idx as u32);
            }
        }
    }
    // Unreachable: HCOD6 is a complete 11-bit prefix code. The
    // `hcod6_is_complete` regression test verifies every 11-bit
    // prefix maps to exactly one entry.
    unreachable!("HCOD6 is a complete 11-bit prefix code; the 11-bit walk must match");
}

/// Write a Codebook 6 codeword to `writer` by index.
///
/// Convenience over `hcod6_encode` + manual `write_u32`. Returns
/// [`Error::SpectralCodebookIndexOutOfRange`] for `idx > 80`. No
/// sign bits follow on the wire (Codebook 6 is signed).
pub fn hcod6_write(writer: &mut BitWriter, idx: u32) -> Result<()> {
    let (len, cw) = hcod6_encode(idx)?;
    writer.write_u32(u32::from(cw), u32::from(len));
    Ok(())
}

// =============================================================================
// Table 4.A.8 — Spectrum Huffman Codebook 7
// =============================================================================
//
// 64 entries, indices 0..=63. Each row is `(length_in_bits,
// codeword)` with `codeword` right-aligned in a `u16` (MSB of the
// wire codeword at bit `length − 1`). Transcribed verbatim from
// ISO/IEC 14496-3:2001(E) §4.A.1 Table 4.A.8.
//
// The codebook is a complete prefix code: Σᵢ 2^(12 − Lᵢ) = 4096 = 2¹².
// This is exhaustively verified by the `hcod7_is_complete` regression
// test (which walks every 12-bit prefix and asserts each maps to
// exactly one entry).
//
// Codebook 7 is the first unsigned pair spectrum book (Table 4.95 row 7:
// `unsigned_cb = 1`, `dim = 2`, `LAV = 7` → `8^2 = 64` entries, each
// coefficient in `0..=7`). The §4.6.3.3 polynomial
// `idx = y * (LAV + 1) + z = y * 8 + z` places the zero-tuple `(0, 0)`
// at index 0 (the origin of the unsigned dim-2 lattice) and the maximum
// tuple `(7, 7)` at index 63 (the far corner). Because Codebook 7 is
// unsigned, a sign-bit suffix follows the Huffman codeword for every
// non-zero coefficient per §4.6.3.3 — the suffix is delivered by
// `crate::spectral_codebook::apply_sign_bits` /
// `crate::spectral_codebook::derive_sign_bits`, separate from the
// Huffman codeword carried here.

/// Number of entries in Table 4.A.8 (`64`, indices `0..=63`).
pub const HCOD7_NUM_ENTRIES: usize = 64;

/// Maximum codeword length emitted by Table 4.A.8 (12 bits).
pub const HCOD7_MAX_LEN: u32 = 12;

/// Table 4.A.8 — `(length_in_bits, codeword)` per index `0..=63`.
///
/// Codewords are right-aligned within the `u16`. To emit one
/// bit-for-bit, write `codeword` as `length` bits MSB-first.
const HCOD7: [(u8, u16); HCOD7_NUM_ENTRIES] = [
    (1, 0x000),  // 0  — zero-tuple (y, z) = (0, 0), 1-bit `0`
    (3, 0x005),  // 1
    (6, 0x037),  // 2
    (7, 0x074),  // 3
    (8, 0x0f2),  // 4
    (9, 0x1eb),  // 5
    (10, 0x3ed), // 6
    (11, 0x7f7), // 7
    (3, 0x004),  // 8
    (4, 0x00c),  // 9
    (6, 0x035),  // 10
    (7, 0x071),  // 11
    (8, 0x0ec),  // 12
    (8, 0x0ee),  // 13
    (9, 0x1ee),  // 14
    (9, 0x1f5),  // 15
    (6, 0x036),  // 16
    (6, 0x034),  // 17
    (7, 0x072),  // 18
    (8, 0x0ea),  // 19
    (8, 0x0f1),  // 20
    (9, 0x1e9),  // 21
    (9, 0x1f3),  // 22
    (10, 0x3f5), // 23
    (7, 0x073),  // 24
    (7, 0x070),  // 25
    (8, 0x0eb),  // 26
    (8, 0x0f0),  // 27
    (9, 0x1f1),  // 28
    (9, 0x1f0),  // 29
    (10, 0x3ec), // 30
    (10, 0x3fa), // 31
    (8, 0x0f3),  // 32
    (8, 0x0ed),  // 33
    (9, 0x1e8),  // 34
    (9, 0x1ef),  // 35
    (10, 0x3ef), // 36
    (10, 0x3f1), // 37
    (10, 0x3f9), // 38
    (11, 0x7fb), // 39
    (9, 0x1ed),  // 40
    (8, 0x0ef),  // 41
    (9, 0x1ea),  // 42
    (9, 0x1f2),  // 43
    (10, 0x3f3), // 44
    (10, 0x3f8), // 45
    (11, 0x7f9), // 46
    (11, 0x7fc), // 47
    (10, 0x3ee), // 48
    (9, 0x1ec),  // 49
    (9, 0x1f4),  // 50
    (10, 0x3f4), // 51
    (10, 0x3f7), // 52
    (11, 0x7f8), // 53
    (12, 0xffd), // 54
    (12, 0xffe), // 55
    (11, 0x7f6), // 56
    (10, 0x3f0), // 57
    (10, 0x3f2), // 58
    (10, 0x3f6), // 59
    (11, 0x7fa), // 60
    (11, 0x7fd), // 61
    (12, 0xffc), // 62
    (12, 0xfff), // 63 — far corner (y, z) = (7, 7)
];

/// Encode a Codebook 7 codeword index (`0..=63`) to the wire Huffman
/// codeword from Table 4.A.8.
///
/// Returns `(length_in_bits, codeword)` with `codeword` right-aligned
/// in the `u16` (MSB at bit `length − 1`). Out-of-range `idx`
/// produces [`Error::SpectralCodebookIndexOutOfRange`]; the legal
/// range is `0..=63` (the 64-entry `8^2` enumeration of every legal
/// unsigned pair with each coefficient in `0..=7`).
///
/// The inverse of [`hcod7_decode`]. Because Codebook 7 is unsigned,
/// callers transmit one sign bit after the codeword for each non-zero
/// coefficient via
/// [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits) /
/// [`derive_sign_bits`](crate::spectral_codebook::derive_sign_bits)
/// — the §4.6.3.3 suffix sits outside the Huffman codeword carried
/// here.
pub fn hcod7_encode(idx: u32) -> Result<(u8, u16)> {
    let entry = HCOD7
        .get(idx as usize)
        .ok_or(Error::SpectralCodebookIndexOutOfRange(7))?;
    Ok(*entry)
}

/// Decode one Codebook 7 Huffman codeword from `reader`, returning
/// the codeword index in `0..=63`.
///
/// The decoder is a straight prefix-match: read one bit at a time
/// (MSB-first), look it up in a flat 64-entry table. The table is
/// small (max codeword length 12 bits, 64 entries) so a single
/// linear scan per bit-extend is cheaper than the storage and
/// build-time cost of a multi-level lookup acceleration table.
/// Returns [`Error::UnexpectedEnd`] on reader underflow.
///
/// The codebook is a **complete** prefix code over 12 bits (Kraft
/// equality `Σᵢ 2^(12 − Lᵢ) = 4096 = 2¹²`), so any 12-bit prefix
/// fully read from `reader` is guaranteed to match exactly one
/// entry — the bottom of the loop is unreachable when `reader`
/// produces 12 bits without underflowing. A purely defensive
/// `unreachable!()` guards the loop fall-through; it is verified
/// dead by the `hcod7_is_complete` regression test that exhaustively
/// walks all `2¹²` 12-bit prefixes.
///
/// The §4.6.3.3 sign-bit suffix lies outside this routine — for
/// unsigned Codebook 7 the caller consumes one sign bit per non-zero
/// coefficient after the Huffman codeword via
/// [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits).
pub fn hcod7_decode(reader: &mut BitReader<'_>) -> Result<u32> {
    let mut acc: u32 = 0;
    for len in 1..=HCOD7_MAX_LEN {
        let bit = reader.read_u32(1).map_err(|_| Error::UnexpectedEnd)?;
        acc = (acc << 1) | bit;
        for (idx, &(entry_len, entry_cw)) in HCOD7.iter().enumerate() {
            if u32::from(entry_len) == len && u32::from(entry_cw) == acc {
                return Ok(idx as u32);
            }
        }
    }
    // Unreachable: HCOD7 is a complete 12-bit prefix code. The
    // `hcod7_is_complete` regression test verifies every 12-bit
    // prefix maps to exactly one entry.
    unreachable!("HCOD7 is a complete 12-bit prefix code; the 12-bit walk must match");
}

/// Write a Codebook 7 codeword to `writer` by index.
///
/// Convenience over `hcod7_encode` + manual `write_u32`. Returns
/// [`Error::SpectralCodebookIndexOutOfRange`] for `idx > 63`. The
/// §4.6.3.3 sign-bit suffix is the caller's responsibility (one
/// suffix bit per non-zero coefficient, low-frequency-first).
pub fn hcod7_write(writer: &mut BitWriter, idx: u32) -> Result<()> {
    let (len, cw) = hcod7_encode(idx)?;
    writer.write_u32(u32::from(cw), u32::from(len));
    Ok(())
}

// =============================================================================
// Table 4.A.9 — Spectrum Huffman Codebook 8
// =============================================================================
//
// 64 entries, indices 0..=63. Each row is `(length_in_bits,
// codeword)` with `codeword` right-aligned in a `u16` (MSB of the
// wire codeword at bit `length − 1`). Transcribed verbatim from
// ISO/IEC 14496-3:2001(E) §4.A.1 Table 4.A.9 (page 198).
//
// The codebook is a complete prefix code: Σᵢ 2^(10 − Lᵢ) = 1024 = 2¹⁰.
// This is exhaustively verified by the `hcod8_is_complete` regression
// test (which walks every 10-bit prefix and asserts each maps to
// exactly one entry).
//
// Codebook 8 is the second unsigned pair spectrum book — it shares
// Codebook 7's Table 4.95 row shape (row 8 column-for-column matches
// row 7 except for the `Codebook listed in Table` cell pointing at
// Table 4.A.9): `unsigned_cb = 1`, `dim = 2`, `LAV = 7` → `(7 + 1)^2
// = 8^2 = 64` entries, each coefficient in `0..=7`. The §4.6.3.3
// unsigned polynomial `idx = y * (LAV + 1) + z = y * 8 + z` places
// the zero-tuple `(0, 0)` at index 0, the interior `(1, 1)` at
// index 9, and the far corner `(7, 7)` at index 63 — the same head
// and far-corner placements Codebook 7 also uses for its unsigned
// dim-2 universe. The Huffman-length tuning differs: Codebook 8
// lifts the zero-tuple off the single-bit codeword (now 5 bits at
// index 0) and migrates the shortest codeword (3 bits `0b000`) to
// the interior tuple `(1, 1)` at index 9. The maximum codeword
// length is 10 bits; exactly four rows reach the ceiling
// (indices 7, 47, 56, 63).
//
// Because Codebook 8 is unsigned, a sign-bit suffix follows the
// Huffman codeword for every non-zero coefficient per §4.6.3.3 —
// the suffix is delivered by `crate::spectral_codebook::apply_sign_bits`
// / `crate::spectral_codebook::derive_sign_bits`, separate from the
// Huffman codeword carried here.

/// Number of entries in Table 4.A.9 (`64`, indices `0..=63`).
pub const HCOD8_NUM_ENTRIES: usize = 64;

/// Maximum codeword length emitted by Table 4.A.9 (10 bits).
pub const HCOD8_MAX_LEN: u32 = 10;

/// Table 4.A.9 — `(length_in_bits, codeword)` per index `0..=63`.
///
/// Codewords are right-aligned within the `u16`. To emit one
/// bit-for-bit, write `codeword` as `length` bits MSB-first.
const HCOD8: [(u8, u16); HCOD8_NUM_ENTRIES] = [
    (5, 0x00e),  // 0 — zero-tuple (y, z) = (0, 0)
    (4, 0x005),  // 1
    (5, 0x010),  // 2
    (6, 0x030),  // 3
    (7, 0x06f),  // 4
    (8, 0x0f1),  // 5
    (9, 0x1fa),  // 6
    (10, 0x3fe), // 7
    (4, 0x003),  // 8
    (3, 0x000),  // 9 — interior (y, z) = (1, 1), shortest 3-bit `0`
    (4, 0x004),  // 10
    (5, 0x012),  // 11
    (6, 0x02c),  // 12
    (7, 0x06a),  // 13
    (7, 0x075),  // 14
    (8, 0x0f8),  // 15
    (5, 0x00f),  // 16
    (4, 0x002),  // 17
    (4, 0x006),  // 18
    (5, 0x014),  // 19
    (6, 0x02e),  // 20
    (7, 0x069),  // 21
    (7, 0x072),  // 22
    (8, 0x0f5),  // 23
    (6, 0x02f),  // 24
    (5, 0x011),  // 25
    (5, 0x013),  // 26
    (6, 0x02a),  // 27
    (6, 0x032),  // 28
    (7, 0x06c),  // 29
    (8, 0x0ec),  // 30
    (8, 0x0fa),  // 31
    (7, 0x071),  // 32
    (6, 0x02b),  // 33
    (6, 0x02d),  // 34
    (6, 0x031),  // 35
    (7, 0x06d),  // 36
    (7, 0x070),  // 37
    (8, 0x0f2),  // 38
    (9, 0x1f9),  // 39
    (8, 0x0ef),  // 40
    (7, 0x068),  // 41
    (6, 0x033),  // 42
    (7, 0x06b),  // 43
    (7, 0x06e),  // 44
    (8, 0x0ee),  // 45
    (8, 0x0f9),  // 46
    (10, 0x3fc), // 47
    (9, 0x1f8),  // 48
    (7, 0x074),  // 49
    (7, 0x073),  // 50
    (8, 0x0ed),  // 51
    (8, 0x0f0),  // 52
    (8, 0x0f6),  // 53
    (9, 0x1f6),  // 54
    (9, 0x1fd),  // 55
    (10, 0x3fd), // 56
    (8, 0x0f3),  // 57
    (8, 0x0f4),  // 58
    (8, 0x0f7),  // 59
    (9, 0x1f7),  // 60
    (9, 0x1fb),  // 61
    (9, 0x1fc),  // 62
    (10, 0x3ff), // 63 — far corner (y, z) = (7, 7)
];

/// Encode a Codebook 8 codeword index (`0..=63`) to the wire Huffman
/// codeword from Table 4.A.9.
///
/// Returns `(length_in_bits, codeword)` with `codeword` right-aligned
/// in the `u16` (MSB at bit `length − 1`). Out-of-range `idx`
/// produces [`Error::SpectralCodebookIndexOutOfRange`]; the legal
/// range is `0..=63` (the 64-entry `8^2` enumeration of every legal
/// unsigned pair with each coefficient in `0..=7`).
///
/// The inverse of [`hcod8_decode`]. Because Codebook 8 is unsigned,
/// callers transmit one sign bit after the codeword for each non-zero
/// coefficient via
/// [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits) /
/// [`derive_sign_bits`](crate::spectral_codebook::derive_sign_bits)
/// — the §4.6.3.3 suffix sits outside the Huffman codeword carried
/// here.
pub fn hcod8_encode(idx: u32) -> Result<(u8, u16)> {
    let entry = HCOD8
        .get(idx as usize)
        .ok_or(Error::SpectralCodebookIndexOutOfRange(8))?;
    Ok(*entry)
}

/// Decode one Codebook 8 Huffman codeword from `reader`, returning
/// the codeword index in `0..=63`.
///
/// The decoder is a straight prefix-match: read one bit at a time
/// (MSB-first), look it up in a flat 64-entry table. The table is
/// small (max codeword length 10 bits, 64 entries) so a single
/// linear scan per bit-extend is cheaper than the storage and
/// build-time cost of a multi-level lookup acceleration table.
/// Returns [`Error::UnexpectedEnd`] on reader underflow.
///
/// The codebook is a **complete** prefix code over 10 bits (Kraft
/// equality `Σᵢ 2^(10 − Lᵢ) = 1024 = 2¹⁰`), so any 10-bit prefix
/// fully read from `reader` is guaranteed to match exactly one
/// entry — the bottom of the loop is unreachable when `reader`
/// produces 10 bits without underflowing. A purely defensive
/// `unreachable!()` guards the loop fall-through; it is verified
/// dead by the `hcod8_is_complete` regression test that exhaustively
/// walks all `2¹⁰` 10-bit prefixes.
///
/// The §4.6.3.3 sign-bit suffix lies outside this routine — for
/// unsigned Codebook 8 the caller consumes one sign bit per non-zero
/// coefficient after the Huffman codeword via
/// [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits).
pub fn hcod8_decode(reader: &mut BitReader<'_>) -> Result<u32> {
    let mut acc: u32 = 0;
    for len in 1..=HCOD8_MAX_LEN {
        let bit = reader.read_u32(1).map_err(|_| Error::UnexpectedEnd)?;
        acc = (acc << 1) | bit;
        for (idx, &(entry_len, entry_cw)) in HCOD8.iter().enumerate() {
            if u32::from(entry_len) == len && u32::from(entry_cw) == acc {
                return Ok(idx as u32);
            }
        }
    }
    // Unreachable: HCOD8 is a complete 10-bit prefix code. The
    // `hcod8_is_complete` regression test verifies every 10-bit
    // prefix maps to exactly one entry.
    unreachable!("HCOD8 is a complete 10-bit prefix code; the 10-bit walk must match");
}

/// Write a Codebook 8 codeword to `writer` by index.
///
/// Convenience over `hcod8_encode` + manual `write_u32`. Returns
/// [`Error::SpectralCodebookIndexOutOfRange`] for `idx > 63`. The
/// §4.6.3.3 sign-bit suffix is the caller's responsibility (one
/// suffix bit per non-zero coefficient, low-frequency-first).
pub fn hcod8_write(writer: &mut BitWriter, idx: u32) -> Result<()> {
    let (len, cw) = hcod8_encode(idx)?;
    writer.write_u32(u32::from(cw), u32::from(len));
    Ok(())
}

// =====================================================================
// Codebook 9 — Table 4.A.10
// =====================================================================
//
// Codebook 9 is the first expanded-LAV unsigned pair spectrum book —
// Table 4.95 row 9 declares `unsigned_cb = 1`, `dim = 2`, `LAV = 12`,
// so the §4.6.3.3 universe shifts to `(12 + 1)^2 = 13^2 = 169`
// entries indexed `0..=168` with each `(y, z)` coefficient in
// `0..=12`. That is a substantial step up from Codebooks 7 and 8's
// shared `8 × 8 = 64`-entry unsigned pair lattice — the `169 / 64 ≈
// 2.6×` universe expansion widens the distribution's tail and lifts
// the codeword ceiling from Codebook 8's 10 bits to **15 bits**, the
// widest non-ESC codeword in the entire Annex 4.A book set. The
// §4.6.3.3 unsigned polynomial `idx = y * (LAV + 1) + z = y * 13 + z`
// places the zero-tuple `(0, 0)` at index 0 and the maximum tuple
// `(12, 12)` at index 168 (`12 * 13 + 12 = 168`). The single-bit
// codeword `0` parks at index 0 — the same shortest-codeword head
// placement Codebook 7 uses for its zero-tuple. Exactly four rows
// reach the 15-bit ceiling (indices 142, 154, 155, 168) — the
// rarest pair magnitudes near the `LAV = 12` cap.
//
// Because Codebook 9 is unsigned, a sign-bit suffix follows the
// Huffman codeword for every non-zero coefficient per §4.6.3.3 —
// the suffix is delivered by `crate::spectral_codebook::apply_sign_bits`
// / `crate::spectral_codebook::derive_sign_bits`, separate from the
// Huffman codeword carried here.

/// Number of entries in Table 4.A.10 (`169`, indices `0..=168`).
pub const HCOD9_NUM_ENTRIES: usize = 169;

/// Maximum codeword length emitted by Table 4.A.10 (15 bits).
pub const HCOD9_MAX_LEN: u32 = 15;

/// Table 4.A.10 — `(length_in_bits, codeword)` per index `0..=168`.
///
/// Codewords are right-aligned within the `u16`. To emit one
/// bit-for-bit, write `codeword` as `length` bits MSB-first.
const HCOD9: [(u8, u16); HCOD9_NUM_ENTRIES] = [
    (1, 0x0000),  // 0 — zero-tuple (y, z) = (0, 0), shortest 1-bit `0`
    (3, 0x0005),  // 1
    (6, 0x0037),  // 2
    (8, 0x00e7),  // 3
    (9, 0x01de),  // 4
    (10, 0x03ce), // 5
    (10, 0x03d9), // 6
    (11, 0x07c8), // 7
    (11, 0x07cd), // 8
    (12, 0x0fc8), // 9
    (12, 0x0fdd), // 10
    (13, 0x1fe4), // 11
    (13, 0x1fec), // 12
    (3, 0x0004),  // 13
    (4, 0x000c),  // 14 — interior (y, z) = (1, 1)
    (6, 0x0035),  // 15
    (7, 0x0072),  // 16
    (8, 0x00ea),  // 17
    (8, 0x00ed),  // 18
    (9, 0x01e2),  // 19
    (10, 0x03d1), // 20
    (10, 0x03d3), // 21
    (10, 0x03e0), // 22
    (11, 0x07d8), // 23
    (12, 0x0fcf), // 24
    (12, 0x0fd5), // 25
    (6, 0x0036),  // 26
    (6, 0x0034),  // 27
    (7, 0x0071),  // 28
    (8, 0x00e8),  // 29
    (8, 0x00ec),  // 30
    (9, 0x01e1),  // 31
    (10, 0x03cf), // 32
    (10, 0x03dd), // 33
    (10, 0x03db), // 34
    (11, 0x07d0), // 35
    (12, 0x0fc7), // 36
    (12, 0x0fd4), // 37
    (12, 0x0fe4), // 38
    (8, 0x00e6),  // 39
    (7, 0x0070),  // 40
    (8, 0x00e9),  // 41
    (9, 0x01dd),  // 42
    (9, 0x01e3),  // 43
    (10, 0x03d2), // 44
    (10, 0x03dc), // 45
    (11, 0x07cc), // 46
    (11, 0x07ca), // 47
    (11, 0x07de), // 48
    (12, 0x0fd8), // 49
    (12, 0x0fea), // 50
    (13, 0x1fdb), // 51
    (9, 0x01df),  // 52
    (8, 0x00eb),  // 53
    (9, 0x01dc),  // 54
    (9, 0x01e6),  // 55
    (10, 0x03d5), // 56
    (10, 0x03de), // 57
    (11, 0x07cb), // 58
    (11, 0x07dd), // 59
    (11, 0x07dc), // 60
    (12, 0x0fcd), // 61
    (12, 0x0fe2), // 62
    (12, 0x0fe7), // 63
    (13, 0x1fe1), // 64
    (10, 0x03d0), // 65
    (9, 0x01e0),  // 66
    (9, 0x01e4),  // 67
    (10, 0x03d6), // 68
    (11, 0x07c5), // 69
    (11, 0x07d1), // 70
    (11, 0x07db), // 71
    (12, 0x0fd2), // 72
    (11, 0x07e0), // 73
    (12, 0x0fd9), // 74
    (12, 0x0feb), // 75
    (13, 0x1fe3), // 76
    (13, 0x1fe9), // 77
    (11, 0x07c4), // 78
    (9, 0x01e5),  // 79
    (10, 0x03d7), // 80
    (11, 0x07c6), // 81
    (11, 0x07cf), // 82
    (11, 0x07da), // 83
    (12, 0x0fcb), // 84
    (12, 0x0fda), // 85
    (12, 0x0fe3), // 86
    (12, 0x0fe9), // 87
    (13, 0x1fe6), // 88
    (13, 0x1ff3), // 89
    (13, 0x1ff7), // 90
    (11, 0x07d3), // 91
    (10, 0x03d8), // 92
    (10, 0x03e1), // 93
    (11, 0x07d4), // 94
    (11, 0x07d9), // 95
    (12, 0x0fd3), // 96
    (12, 0x0fde), // 97
    (13, 0x1fdd), // 98
    (13, 0x1fd9), // 99
    (13, 0x1fe2), // 100
    (13, 0x1fea), // 101
    (13, 0x1ff1), // 102
    (13, 0x1ff6), // 103
    (11, 0x07d2), // 104
    (10, 0x03d4), // 105
    (10, 0x03da), // 106
    (11, 0x07c7), // 107
    (11, 0x07d7), // 108
    (11, 0x07e2), // 109
    (12, 0x0fce), // 110
    (12, 0x0fdb), // 111
    (13, 0x1fd8), // 112
    (13, 0x1fee), // 113
    (14, 0x3ff0), // 114
    (13, 0x1ff4), // 115
    (14, 0x3ff2), // 116
    (11, 0x07e1), // 117
    (10, 0x03df), // 118
    (11, 0x07c9), // 119
    (11, 0x07d6), // 120
    (12, 0x0fca), // 121
    (12, 0x0fd0), // 122
    (12, 0x0fe5), // 123
    (12, 0x0fe6), // 124
    (13, 0x1feb), // 125
    (13, 0x1fef), // 126
    (14, 0x3ff3), // 127
    (14, 0x3ff4), // 128
    (14, 0x3ff5), // 129
    (12, 0x0fe0), // 130
    (11, 0x07ce), // 131
    (11, 0x07d5), // 132
    (12, 0x0fc6), // 133
    (12, 0x0fd1), // 134
    (12, 0x0fe1), // 135
    (13, 0x1fe0), // 136
    (13, 0x1fe8), // 137
    (13, 0x1ff0), // 138
    (14, 0x3ff1), // 139
    (14, 0x3ff8), // 140
    (14, 0x3ff6), // 141
    (15, 0x7ffc), // 142
    (12, 0x0fe8), // 143
    (11, 0x07df), // 144
    (12, 0x0fc9), // 145
    (12, 0x0fd7), // 146
    (12, 0x0fdc), // 147
    (13, 0x1fdc), // 148
    (13, 0x1fdf), // 149
    (13, 0x1fed), // 150
    (13, 0x1ff5), // 151
    (14, 0x3ff9), // 152
    (14, 0x3ffb), // 153
    (15, 0x7ffd), // 154
    (15, 0x7ffe), // 155
    (13, 0x1fe7), // 156
    (12, 0x0fcc), // 157
    (12, 0x0fd6), // 158
    (12, 0x0fdf), // 159
    (13, 0x1fde), // 160
    (13, 0x1fda), // 161
    (13, 0x1fe5), // 162
    (13, 0x1ff2), // 163
    (14, 0x3ffa), // 164
    (14, 0x3ff7), // 165
    (14, 0x3ffc), // 166
    (14, 0x3ffd), // 167
    (15, 0x7fff), // 168 — far corner (y, z) = (12, 12)
];

/// Encode a Codebook 9 codeword index (`0..=168`) to the wire Huffman
/// codeword from Table 4.A.10.
///
/// Returns `(length_in_bits, codeword)` with `codeword` right-aligned
/// in the `u16` (MSB at bit `length − 1`). Out-of-range `idx`
/// produces [`Error::SpectralCodebookIndexOutOfRange`]; the legal
/// range is `0..=168` (the 169-entry `13^2` enumeration of every
/// legal unsigned pair with each coefficient in `0..=12`).
///
/// The inverse of [`hcod9_decode`]. Because Codebook 9 is unsigned,
/// callers transmit one sign bit after the codeword for each non-zero
/// coefficient via
/// [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits) /
/// [`derive_sign_bits`](crate::spectral_codebook::derive_sign_bits)
/// — the §4.6.3.3 suffix sits outside the Huffman codeword carried
/// here.
pub fn hcod9_encode(idx: u32) -> Result<(u8, u16)> {
    let entry = HCOD9
        .get(idx as usize)
        .ok_or(Error::SpectralCodebookIndexOutOfRange(9))?;
    Ok(*entry)
}

/// Decode one Codebook 9 Huffman codeword from `reader`, returning
/// the codeword index in `0..=168`.
///
/// The decoder is a straight prefix-match: read one bit at a time
/// (MSB-first), look it up in a flat 169-entry table. The table is
/// small enough (max codeword length 15 bits, 169 entries) that a
/// single linear scan per bit-extend is cheaper than the storage
/// and build-time cost of a multi-level lookup acceleration table.
/// Returns [`Error::UnexpectedEnd`] on reader underflow.
///
/// The codebook is a **complete** prefix code over 15 bits (Kraft
/// equality `Σᵢ 2^(15 − Lᵢ) = 32768 = 2¹⁵`), so any 15-bit prefix
/// fully read from `reader` is guaranteed to match exactly one
/// entry — the bottom of the loop is unreachable when `reader`
/// produces 15 bits without underflowing. A purely defensive
/// `unreachable!()` guards the loop fall-through; it is verified
/// dead by the `hcod9_is_complete` regression test that exhaustively
/// walks all `2¹⁵` 15-bit prefixes.
///
/// The §4.6.3.3 sign-bit suffix lies outside this routine — for
/// unsigned Codebook 9 the caller consumes one sign bit per non-zero
/// coefficient after the Huffman codeword via
/// [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits).
pub fn hcod9_decode(reader: &mut BitReader<'_>) -> Result<u32> {
    let mut acc: u32 = 0;
    for len in 1..=HCOD9_MAX_LEN {
        let bit = reader.read_u32(1).map_err(|_| Error::UnexpectedEnd)?;
        acc = (acc << 1) | bit;
        for (idx, &(entry_len, entry_cw)) in HCOD9.iter().enumerate() {
            if u32::from(entry_len) == len && u32::from(entry_cw) == acc {
                return Ok(idx as u32);
            }
        }
    }
    // Unreachable: HCOD9 is a complete 15-bit prefix code. The
    // `hcod9_is_complete` regression test verifies every 15-bit
    // prefix maps to exactly one entry.
    unreachable!("HCOD9 is a complete 15-bit prefix code; the 15-bit walk must match");
}

/// Write a Codebook 9 codeword to `writer` by index.
///
/// Convenience over `hcod9_encode` + manual `write_u32`. Returns
/// [`Error::SpectralCodebookIndexOutOfRange`] for `idx > 168`. The
/// §4.6.3.3 sign-bit suffix is the caller's responsibility (one
/// suffix bit per non-zero coefficient, low-frequency-first).
pub fn hcod9_write(writer: &mut BitWriter, idx: u32) -> Result<()> {
    let (len, cw) = hcod9_encode(idx)?;
    writer.write_u32(u32::from(cw), u32::from(len));
    Ok(())
}

// =====================================================================
// Codebook 10 — Table 4.A.11
// =====================================================================
//
// Codebook 10 is the second expanded-LAV unsigned pair spectrum book —
// Table 4.95 row 10 mirrors Codebook 9's row 9 column-for-column
// (`unsigned_cb = 1`, `dim = 2`, `LAV = 12`) so the §4.6.3.3 universe
// is the same `13 × 13 = 169`-entry lattice indexed `0..=168` with
// each `(y, z)` coefficient in `0..=12`. The §4.6.3.3 unsigned
// polynomial `idx = y * (LAV + 1) + z = y * 13 + z` places the
// zero-tuple `(0, 0)` at index 0 and the maximum tuple `(12, 12)` at
// index 168 (`12 * 13 + 12 = 168`). Where Codebook 9 parks the
// single-bit codeword `0` on the zero-tuple at index 0, Codebook 10
// lifts the zero-tuple to a 6-bit `0b100010` (`0x22`) and migrates
// the shortest codeword (4 bits) onto the interior `(1, 1)` at
// index 14 with codeword `0b0000` — the same head-displacement
// pattern Codebook 8 uses to relocate its shortest slot off the
// zero-tuple. Exactly three rows reach the 4-bit floor (indices
// 14, 15, 27 with codewords `0x0`, `0x1`, `0x2`), reflecting an
// encoder target whose magnitude statistics are denser around
// `(±1, ±1) .. (±2, ±2)` than Codebook 9's zero-heavy distribution.
// The maximum codeword length is **12 bits** — a 3-bit pull-down
// from Codebook 9's 15-bit ceiling — and exactly eight rows reach
// that 12-bit ceiling (indices 12, 129, 142, 155, 165, 166, 167,
// 168 with codewords `0xffd, 0xffa, 0xff9, 0xffb, 0xff8, 0xffe,
// 0xffc, 0xfff`), the rarest pair magnitudes near the `LAV = 12`
// cap.
//
// Because Codebook 10 is unsigned, a sign-bit suffix follows the
// Huffman codeword for every non-zero coefficient per §4.6.3.3 —
// the suffix is delivered by `crate::spectral_codebook::apply_sign_bits`
// / `crate::spectral_codebook::derive_sign_bits`, separate from the
// Huffman codeword carried here.

/// Number of entries in Table 4.A.11 (`169`, indices `0..=168`).
pub const HCOD10_NUM_ENTRIES: usize = 169;

/// Maximum codeword length emitted by Table 4.A.11 (12 bits).
pub const HCOD10_MAX_LEN: u32 = 12;

/// Table 4.A.11 — `(length_in_bits, codeword)` per index `0..=168`.
///
/// Codewords are right-aligned within the `u16`. To emit one
/// bit-for-bit, write `codeword` as `length` bits MSB-first.
const HCOD10: [(u8, u16); HCOD10_NUM_ENTRIES] = [
    (6, 0x0022),  // 0 — zero-tuple (y, z) = (0, 0)
    (5, 0x0008),  // 1
    (6, 0x001d),  // 2
    (6, 0x0026),  // 3
    (7, 0x005f),  // 4
    (8, 0x00d3),  // 5
    (9, 0x01cf),  // 6
    (10, 0x03d0), // 7
    (10, 0x03d7), // 8
    (10, 0x03ed), // 9
    (11, 0x07f0), // 10
    (11, 0x07f6), // 11
    (12, 0x0ffd), // 12
    (5, 0x0007),  // 13
    (4, 0x0000),  // 14 — interior (y, z) = (1, 1), shortest 4-bit `0b0000`
    (4, 0x0001),  // 15
    (5, 0x0009),  // 16
    (6, 0x0020),  // 17
    (7, 0x0054),  // 18
    (7, 0x0060),  // 19
    (8, 0x00d5),  // 20
    (8, 0x00dc),  // 21
    (9, 0x01d4),  // 22
    (10, 0x03cd), // 23
    (10, 0x03de), // 24
    (11, 0x07e7), // 25
    (6, 0x001c),  // 26
    (4, 0x0002),  // 27
    (5, 0x0006),  // 28
    (5, 0x000c),  // 29
    (6, 0x001e),  // 30
    (6, 0x0028),  // 31
    (7, 0x005b),  // 32
    (8, 0x00cd),  // 33
    (8, 0x00d9),  // 34
    (9, 0x01ce),  // 35
    (9, 0x01dc),  // 36
    (10, 0x03d9), // 37
    (10, 0x03f1), // 38
    (6, 0x0025),  // 39
    (5, 0x000b),  // 40
    (5, 0x000a),  // 41
    (5, 0x000d),  // 42
    (6, 0x0024),  // 43
    (7, 0x0057),  // 44
    (7, 0x0061),  // 45
    (8, 0x00cc),  // 46
    (8, 0x00dd),  // 47
    (9, 0x01cc),  // 48
    (9, 0x01de),  // 49
    (10, 0x03d3), // 50
    (10, 0x03e7), // 51
    (7, 0x005d),  // 52
    (6, 0x0021),  // 53
    (6, 0x001f),  // 54
    (6, 0x0023),  // 55
    (6, 0x0027),  // 56
    (7, 0x0059),  // 57
    (7, 0x0064),  // 58
    (8, 0x00d8),  // 59
    (8, 0x00df),  // 60
    (9, 0x01d2),  // 61
    (9, 0x01e2),  // 62
    (10, 0x03dd), // 63
    (10, 0x03ee), // 64
    (8, 0x00d1),  // 65
    (7, 0x0055),  // 66
    (6, 0x0029),  // 67
    (7, 0x0056),  // 68
    (7, 0x0058),  // 69
    (7, 0x0062),  // 70
    (8, 0x00ce),  // 71
    (8, 0x00e0),  // 72
    (8, 0x00e2),  // 73
    (9, 0x01da),  // 74
    (10, 0x03d4), // 75
    (10, 0x03e3), // 76
    (11, 0x07eb), // 77
    (9, 0x01c9),  // 78
    (7, 0x005e),  // 79
    (7, 0x005a),  // 80
    (7, 0x005c),  // 81
    (7, 0x0063),  // 82
    (8, 0x00ca),  // 83
    (8, 0x00da),  // 84
    (9, 0x01c7),  // 85
    (9, 0x01ca),  // 86
    (9, 0x01e0),  // 87
    (10, 0x03db), // 88
    (10, 0x03e8), // 89
    (11, 0x07ec), // 90
    (9, 0x01e3),  // 91
    (8, 0x00d2),  // 92
    (8, 0x00cb),  // 93
    (8, 0x00d0),  // 94
    (8, 0x00d7),  // 95
    (8, 0x00db),  // 96
    (9, 0x01c6),  // 97
    (9, 0x01d5),  // 98
    (9, 0x01d8),  // 99
    (10, 0x03ca), // 100
    (10, 0x03da), // 101
    (11, 0x07ea), // 102
    (11, 0x07f1), // 103
    (9, 0x01e1),  // 104
    (8, 0x00d4),  // 105
    (8, 0x00cf),  // 106
    (8, 0x00d6),  // 107
    (8, 0x00de),  // 108
    (8, 0x00e1),  // 109
    (9, 0x01d0),  // 110
    (9, 0x01d6),  // 111
    (10, 0x03d1), // 112
    (10, 0x03d5), // 113
    (10, 0x03f2), // 114
    (11, 0x07ee), // 115
    (11, 0x07fb), // 116
    (10, 0x03e9), // 117
    (9, 0x01cd),  // 118
    (9, 0x01c8),  // 119
    (9, 0x01cb),  // 120
    (9, 0x01d1),  // 121
    (9, 0x01d7),  // 122
    (9, 0x01df),  // 123
    (10, 0x03cf), // 124
    (10, 0x03e0), // 125
    (10, 0x03ef), // 126
    (11, 0x07e6), // 127
    (11, 0x07f8), // 128
    (12, 0x0ffa), // 129
    (10, 0x03eb), // 130
    (9, 0x01dd),  // 131
    (9, 0x01d3),  // 132
    (9, 0x01d9),  // 133
    (9, 0x01db),  // 134
    (10, 0x03d2), // 135
    (10, 0x03cc), // 136
    (10, 0x03dc), // 137
    (10, 0x03ea), // 138
    (11, 0x07ed), // 139
    (11, 0x07f3), // 140
    (11, 0x07f9), // 141
    (12, 0x0ff9), // 142
    (11, 0x07f2), // 143
    (10, 0x03ce), // 144
    (9, 0x01e4),  // 145
    (10, 0x03cb), // 146
    (10, 0x03d8), // 147
    (10, 0x03d6), // 148
    (10, 0x03e2), // 149
    (10, 0x03e5), // 150
    (11, 0x07e8), // 151
    (11, 0x07f4), // 152
    (11, 0x07f5), // 153
    (11, 0x07f7), // 154
    (12, 0x0ffb), // 155
    (11, 0x07fa), // 156
    (10, 0x03ec), // 157
    (10, 0x03df), // 158
    (10, 0x03e1), // 159
    (10, 0x03e4), // 160
    (10, 0x03e6), // 161
    (10, 0x03f0), // 162
    (11, 0x07e9), // 163
    (11, 0x07ef), // 164
    (12, 0x0ff8), // 165
    (12, 0x0ffe), // 166
    (12, 0x0ffc), // 167
    (12, 0x0fff), // 168 — far corner (y, z) = (12, 12)
];

/// Encode a Codebook 10 codeword index (`0..=168`) to the wire Huffman
/// codeword from Table 4.A.11.
///
/// Returns `(length_in_bits, codeword)` with `codeword` right-aligned
/// in the `u16` (MSB at bit `length − 1`). Out-of-range `idx`
/// produces [`Error::SpectralCodebookIndexOutOfRange`]; the legal
/// range is `0..=168` (the 169-entry `13^2` enumeration of every
/// legal unsigned pair with each coefficient in `0..=12`).
///
/// The inverse of [`hcod10_decode`]. Because Codebook 10 is unsigned,
/// callers transmit one sign bit after the codeword for each non-zero
/// coefficient via
/// [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits) /
/// [`derive_sign_bits`](crate::spectral_codebook::derive_sign_bits)
/// — the §4.6.3.3 suffix sits outside the Huffman codeword carried
/// here.
pub fn hcod10_encode(idx: u32) -> Result<(u8, u16)> {
    let entry = HCOD10
        .get(idx as usize)
        .ok_or(Error::SpectralCodebookIndexOutOfRange(10))?;
    Ok(*entry)
}

/// Decode one Codebook 10 Huffman codeword from `reader`, returning
/// the codeword index in `0..=168`.
///
/// The decoder is a straight prefix-match: read one bit at a time
/// (MSB-first), look it up in a flat 169-entry table. The table is
/// small enough (max codeword length 12 bits, 169 entries) that a
/// single linear scan per bit-extend is cheaper than the storage
/// and build-time cost of a multi-level lookup acceleration table.
/// Returns [`Error::UnexpectedEnd`] on reader underflow.
///
/// The codebook is a **complete** prefix code over 12 bits (Kraft
/// equality `Σᵢ 2^(12 − Lᵢ) = 4096 = 2¹²`), so any 12-bit prefix
/// fully read from `reader` is guaranteed to match exactly one
/// entry — the bottom of the loop is unreachable when `reader`
/// produces 12 bits without underflowing. A purely defensive
/// `unreachable!()` guards the loop fall-through; it is verified
/// dead by the `hcod10_is_complete` regression test that
/// exhaustively walks all `2¹²` 12-bit prefixes.
///
/// The §4.6.3.3 sign-bit suffix lies outside this routine — for
/// unsigned Codebook 10 the caller consumes one sign bit per
/// non-zero coefficient after the Huffman codeword via
/// [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits).
pub fn hcod10_decode(reader: &mut BitReader<'_>) -> Result<u32> {
    let mut acc: u32 = 0;
    for len in 1..=HCOD10_MAX_LEN {
        let bit = reader.read_u32(1).map_err(|_| Error::UnexpectedEnd)?;
        acc = (acc << 1) | bit;
        for (idx, &(entry_len, entry_cw)) in HCOD10.iter().enumerate() {
            if u32::from(entry_len) == len && u32::from(entry_cw) == acc {
                return Ok(idx as u32);
            }
        }
    }
    // Unreachable: HCOD10 is a complete 12-bit prefix code. The
    // `hcod10_is_complete` regression test verifies every 12-bit
    // prefix maps to exactly one entry.
    unreachable!("HCOD10 is a complete 12-bit prefix code; the 12-bit walk must match");
}

/// Write a Codebook 10 codeword to `writer` by index.
///
/// Convenience over `hcod10_encode` + manual `write_u32`. Returns
/// [`Error::SpectralCodebookIndexOutOfRange`] for `idx > 168`. The
/// §4.6.3.3 sign-bit suffix is the caller's responsibility (one
/// suffix bit per non-zero coefficient, low-frequency-first).
pub fn hcod10_write(writer: &mut BitWriter, idx: u32) -> Result<()> {
    let (len, cw) = hcod10_encode(idx)?;
    writer.write_u32(u32::from(cw), u32::from(len));
    Ok(())
}

// =====================================================================
// Codebook 11 — Table 4.A.12
// =====================================================================
//
// Codebook 11 is the only AAC spectrum book that carries an **escape
// (ESC) sequence**. Table 4.95 row 11 declares `unsigned_cb = 1`,
// `dim = 2`, `LAV = 16` and an ESC threshold of `8191` — the §4.6.1.3
// `x_quant` ceiling. The in-band Huffman universe is therefore the
// `(LAV + 1)^dim = 17^2 = 289`-entry lattice indexed `0..=288` with
// each `(y, z)` coefficient in `0..=16`. A coefficient value of `16`
// in either `y` or `z` is **not** a literal 16: per §4.6.3.3 it is the
// `escape_flag` that signals an `escape_sequence` follows the
// Huffman codeword (and any sign-bit suffix). The
// `escape_sequence` is a unary `escape_prefix` of N `1` bits, a
// `0` `escape_separator`, and an `(N + 4)`-bit unsigned `escape_word`,
// whose reconstructed magnitude is `2^(N + 4) + escape_word`. The
// ESC bridge sits in [`crate::spectral_codebook::decode_esc_value`]
// / [`crate::spectral_codebook::encode_esc_value`] and is **not**
// part of the Huffman codeword carried here; this module's
// `hcod11_encode` / `hcod11_decode` cover the codeword only.
//
// The §4.6.3.3 unsigned polynomial `idx = y * (LAV + 1) + z = y * 17
// + z` parks the zero-tuple `(0, 0)` at index 0 with the 4-bit
// codeword `0b0000` — the shortest slot. The interior pair `(1, 1)`
// lives at index `1 * 17 + 1 = 18` and shares the 4-bit floor with
// the zero-tuple (codeword `0b0001`). The far corner `(16, 16)` —
// both coefficients flagged as ESC — lives at index `16 * 17 + 16 =
// 288` with the 5-bit `0b00100` (`0x04`); the `(0, 16)` half-ESC
// tuple lives at index 16 with the 10-bit `0x38e`; the `(16, 0)`
// half-ESC tuple lives at index `16 * 17 = 272` with the 9-bit
// `0x1c2`. The maximum codeword length is **12 bits** — matching
// Codebook 10's ceiling — and exactly six rows reach that 12-bit
// ceiling (indices 12, 14, 15, 255, 269, 270 with codewords
// `0xffb`, `0xffa`, `0xffe`, `0xffd`, `0xffc`, `0xfff`). Exactly two
// rows reach the 4-bit floor: indices 0 and 18 (the zero-tuple and
// the interior `(1, 1)` pair). The codeword-length histogram is
// `{4: 2, 5: 6, 6: 7, 7: 16, 8: 59, 9: 55, 10: 95, 11: 43, 12: 6}`.
//
// Because Codebook 11 is unsigned, a sign-bit suffix follows the
// Huffman codeword for every non-zero coefficient per §4.6.3.3 —
// the suffix is delivered by `crate::spectral_codebook::apply_sign_bits`
// / `crate::spectral_codebook::derive_sign_bits`, separate from the
// Huffman codeword carried here. The §4.6.3.3 wire layout for an
// in-band coefficient pair is: `<Huffman codeword>` then `0..=2`
// sign bits (one per non-zero coefficient). When `y` or `z` is at
// the ESC threshold (`= 16`), the wire layout extends with the
// `escape_sequence` bridge per §4.6.3 (handled outside this
// module).

/// Number of entries in Table 4.A.12 (`289`, indices `0..=288`).
pub const HCOD11_NUM_ENTRIES: usize = 289;

/// Maximum codeword length emitted by Table 4.A.12 (12 bits).
pub const HCOD11_MAX_LEN: u32 = 12;

/// Table 4.A.12 — `(length_in_bits, codeword)` per index `0..=288`.
///
/// Codewords are right-aligned within the `u16`. To emit one
/// bit-for-bit, write `codeword` as `length` bits MSB-first.
///
/// A coefficient value of `16` in either slot of the decoded
/// `(y, z)` pair is the §4.6.3.3 `escape_flag` — the actual
/// magnitude is reconstructed by the
/// [`crate::spectral_codebook::decode_esc_value`] bridge from the
/// `escape_sequence` that follows the Huffman codeword (and any
/// sign-bit suffix) on the wire.
const HCOD11: [(u8, u16); HCOD11_NUM_ENTRIES] = [
    (4, 0x0000),  // 0 — zero-tuple (y, z) = (0, 0)
    (5, 0x0006),  // 1
    (6, 0x0019),  // 2
    (7, 0x003d),  // 3
    (8, 0x009c),  // 4
    (8, 0x00c6),  // 5
    (9, 0x01a7),  // 6
    (10, 0x0390), // 7
    (10, 0x03c2), // 8
    (10, 0x03df), // 9
    (11, 0x07e6), // 10
    (11, 0x07f3), // 11
    (12, 0x0ffb), // 12
    (11, 0x07ec), // 13
    (12, 0x0ffa), // 14
    (12, 0x0ffe), // 15
    (10, 0x038e), // 16 — (y, z) = (0, 16) — z at ESC threshold
    (5, 0x0005),  // 17
    (4, 0x0001),  // 18 — interior (y, z) = (1, 1), shortest 4-bit `0b0000`
    (5, 0x0008),  // 19
    (6, 0x0014),  // 20
    (7, 0x0037),  // 21
    (7, 0x0042),  // 22
    (8, 0x0092),  // 23
    (8, 0x00af),  // 24
    (9, 0x0191),  // 25
    (9, 0x01a5),  // 26
    (9, 0x01b5),  // 27
    (10, 0x039e), // 28
    (10, 0x03c0), // 29
    (10, 0x03a2), // 30
    (10, 0x03cd), // 31
    (11, 0x07d6), // 32
    (8, 0x00ae),  // 33
    (6, 0x0017),  // 34
    (5, 0x0007),  // 35
    (5, 0x0009),  // 36
    (6, 0x0018),  // 37
    (7, 0x0039),  // 38
    (7, 0x0040),  // 39
    (8, 0x008e),  // 40
    (8, 0x00a3),  // 41
    (8, 0x00b8),  // 42
    (9, 0x0199),  // 43
    (9, 0x01ac),  // 44
    (9, 0x01c1),  // 45
    (10, 0x03b1), // 46
    (10, 0x0396), // 47
    (10, 0x03be), // 48
    (10, 0x03ca), // 49
    (8, 0x009d),  // 50
    (7, 0x003c),  // 51
    (6, 0x0015),  // 52
    (6, 0x0016),  // 53
    (6, 0x001a),  // 54
    (7, 0x003b),  // 55
    (7, 0x0044),  // 56
    (8, 0x0091),  // 57
    (8, 0x00a5),  // 58
    (8, 0x00be),  // 59
    (9, 0x0196),  // 60
    (9, 0x01ae),  // 61
    (9, 0x01b9),  // 62
    (10, 0x03a1), // 63
    (10, 0x0391), // 64
    (10, 0x03a5), // 65
    (10, 0x03d5), // 66
    (8, 0x0094),  // 67
    (8, 0x009a),  // 68
    (7, 0x0036),  // 69
    (7, 0x0038),  // 70
    (7, 0x003a),  // 71
    (7, 0x0041),  // 72
    (8, 0x008c),  // 73
    (8, 0x009b),  // 74
    (8, 0x00b0),  // 75
    (8, 0x00c3),  // 76
    (9, 0x019e),  // 77
    (9, 0x01ab),  // 78
    (9, 0x01bc),  // 79
    (10, 0x039f), // 80
    (10, 0x038f), // 81
    (10, 0x03a9), // 82
    (10, 0x03cf), // 83
    (8, 0x0093),  // 84
    (8, 0x00bf),  // 85
    (7, 0x003e),  // 86
    (7, 0x003f),  // 87
    (7, 0x0043),  // 88
    (7, 0x0045),  // 89
    (8, 0x009e),  // 90
    (8, 0x00a7),  // 91
    (8, 0x00b9),  // 92
    (9, 0x0194),  // 93
    (9, 0x01a2),  // 94
    (9, 0x01ba),  // 95
    (9, 0x01c3),  // 96
    (10, 0x03a6), // 97
    (10, 0x03a7), // 98
    (10, 0x03bb), // 99
    (10, 0x03d4), // 100
    (8, 0x009f),  // 101
    (9, 0x01a0),  // 102
    (8, 0x008f),  // 103
    (8, 0x008d),  // 104
    (8, 0x0090),  // 105
    (8, 0x0098),  // 106
    (8, 0x00a6),  // 107
    (8, 0x00b6),  // 108
    (8, 0x00c4),  // 109
    (9, 0x019f),  // 110
    (9, 0x01af),  // 111
    (9, 0x01bf),  // 112
    (10, 0x0399), // 113
    (10, 0x03bf), // 114
    (10, 0x03b4), // 115
    (10, 0x03c9), // 116
    (10, 0x03e7), // 117
    (8, 0x00a8),  // 118
    (9, 0x01b6),  // 119
    (8, 0x00ab),  // 120
    (8, 0x00a4),  // 121
    (8, 0x00aa),  // 122
    (8, 0x00b2),  // 123
    (8, 0x00c2),  // 124
    (8, 0x00c5),  // 125
    (9, 0x0198),  // 126
    (9, 0x01a4),  // 127
    (9, 0x01b8),  // 128
    (10, 0x038c), // 129
    (10, 0x03a4), // 130
    (10, 0x03c4), // 131
    (10, 0x03c6), // 132
    (10, 0x03dd), // 133
    (10, 0x03e8), // 134
    (8, 0x00ad),  // 135
    (10, 0x03af), // 136
    (9, 0x0192),  // 137
    (8, 0x00bd),  // 138
    (8, 0x00bc),  // 139
    (9, 0x018e),  // 140
    (9, 0x0197),  // 141
    (9, 0x019a),  // 142
    (9, 0x01a3),  // 143
    (9, 0x01b1),  // 144
    (10, 0x038d), // 145
    (10, 0x0398), // 146
    (10, 0x03b7), // 147
    (10, 0x03d3), // 148
    (10, 0x03d1), // 149
    (10, 0x03db), // 150
    (11, 0x07dd), // 151
    (8, 0x00b4),  // 152
    (10, 0x03de), // 153
    (9, 0x01a9),  // 154
    (9, 0x019b),  // 155
    (9, 0x019c),  // 156
    (9, 0x01a1),  // 157
    (9, 0x01aa),  // 158
    (9, 0x01ad),  // 159
    (9, 0x01b3),  // 160
    (10, 0x038b), // 161
    (10, 0x03b2), // 162
    (10, 0x03b8), // 163
    (10, 0x03ce), // 164
    (10, 0x03e1), // 165
    (10, 0x03e0), // 166
    (11, 0x07d2), // 167
    (11, 0x07e5), // 168
    (8, 0x00b7),  // 169
    (11, 0x07e3), // 170
    (9, 0x01bb),  // 171
    (9, 0x01a8),  // 172
    (9, 0x01a6),  // 173
    (9, 0x01b0),  // 174
    (9, 0x01b2),  // 175
    (9, 0x01b7),  // 176
    (10, 0x039b), // 177
    (10, 0x039a), // 178
    (10, 0x03ba), // 179
    (10, 0x03b5), // 180
    (10, 0x03d6), // 181
    (11, 0x07d7), // 182
    (10, 0x03e4), // 183
    (11, 0x07d8), // 184
    (11, 0x07ea), // 185
    (8, 0x00ba),  // 186
    (11, 0x07e8), // 187
    (10, 0x03a0), // 188
    (9, 0x01bd),  // 189
    (9, 0x01b4),  // 190
    (10, 0x038a), // 191
    (9, 0x01c4),  // 192
    (10, 0x0392), // 193
    (10, 0x03aa), // 194
    (10, 0x03b0), // 195
    (10, 0x03bc), // 196
    (10, 0x03d7), // 197
    (11, 0x07d4), // 198
    (11, 0x07dc), // 199
    (11, 0x07db), // 200
    (11, 0x07d5), // 201
    (11, 0x07f0), // 202
    (8, 0x00c1),  // 203
    (11, 0x07fb), // 204
    (10, 0x03c8), // 205
    (10, 0x03a3), // 206
    (10, 0x0395), // 207
    (10, 0x039d), // 208
    (10, 0x03ac), // 209
    (10, 0x03ae), // 210
    (10, 0x03c5), // 211
    (10, 0x03d8), // 212
    (10, 0x03e2), // 213
    (10, 0x03e6), // 214
    (11, 0x07e4), // 215
    (11, 0x07e7), // 216
    (11, 0x07e0), // 217
    (11, 0x07e9), // 218
    (11, 0x07f7), // 219
    (9, 0x0190),  // 220
    (11, 0x07f2), // 221
    (10, 0x0393), // 222
    (9, 0x01be),  // 223
    (9, 0x01c0),  // 224
    (10, 0x0394), // 225
    (10, 0x0397), // 226
    (10, 0x03ad), // 227
    (10, 0x03c3), // 228
    (10, 0x03c1), // 229
    (10, 0x03d2), // 230
    (11, 0x07da), // 231
    (11, 0x07d9), // 232
    (11, 0x07df), // 233
    (11, 0x07eb), // 234
    (11, 0x07f4), // 235
    (11, 0x07fa), // 236
    (9, 0x0195),  // 237
    (11, 0x07f8), // 238
    (10, 0x03bd), // 239
    (10, 0x039c), // 240
    (10, 0x03ab), // 241
    (10, 0x03a8), // 242
    (10, 0x03b3), // 243
    (10, 0x03b9), // 244
    (10, 0x03d0), // 245
    (10, 0x03e3), // 246
    (10, 0x03e5), // 247
    (11, 0x07e2), // 248
    (11, 0x07de), // 249
    (11, 0x07ed), // 250
    (11, 0x07f1), // 251
    (11, 0x07f9), // 252
    (11, 0x07fc), // 253
    (9, 0x0193),  // 254
    (12, 0x0ffd), // 255
    (10, 0x03dc), // 256
    (10, 0x03b6), // 257
    (10, 0x03c7), // 258
    (10, 0x03cc), // 259
    (10, 0x03cb), // 260
    (10, 0x03d9), // 261
    (10, 0x03da), // 262
    (11, 0x07d3), // 263
    (11, 0x07e1), // 264
    (11, 0x07ee), // 265
    (11, 0x07ef), // 266
    (11, 0x07f5), // 267
    (11, 0x07f6), // 268
    (12, 0x0ffc), // 269
    (12, 0x0fff), // 270
    (9, 0x019d),  // 271
    (9, 0x01c2),  // 272 — (y, z) = (16, 0) — y at ESC threshold
    (8, 0x00b5),  // 273
    (8, 0x00a1),  // 274
    (8, 0x0096),  // 275
    (8, 0x0097),  // 276
    (8, 0x0095),  // 277
    (8, 0x0099),  // 278
    (8, 0x00a0),  // 279
    (8, 0x00a2),  // 280
    (8, 0x00ac),  // 281
    (8, 0x00a9),  // 282
    (8, 0x00b1),  // 283
    (8, 0x00b3),  // 284
    (8, 0x00bb),  // 285
    (8, 0x00c0),  // 286
    (9, 0x018f),  // 287
    (5, 0x0004),  // 288 — far corner (y, z) = (16, 16) — both at ESC threshold
];

/// Encode a Codebook 11 codeword index (`0..=288`) to the wire Huffman
/// codeword from Table 4.A.12.
///
/// Returns `(length_in_bits, codeword)` with `codeword` right-aligned
/// in the `u16` (MSB at bit `length − 1`). Out-of-range `idx`
/// produces [`Error::SpectralCodebookIndexOutOfRange`]; the legal
/// range is `0..=288` (the 289-entry `17^2` enumeration of every
/// legal unsigned pair with each coefficient in `0..=16` where `16`
/// is the §4.6.3.3 escape flag).
///
/// The inverse of [`hcod11_decode`]. Because Codebook 11 is unsigned,
/// callers transmit one sign bit after the codeword for each non-zero
/// coefficient via
/// [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits) /
/// [`derive_sign_bits`](crate::spectral_codebook::derive_sign_bits)
/// — the §4.6.3.3 suffix sits outside the Huffman codeword carried
/// here. When either coefficient is `16`, the ESC sequence from
/// [`encode_esc_value`](crate::spectral_codebook::encode_esc_value)
/// follows the sign-bit suffix; the ESC bridge is also outside this
/// module.
pub fn hcod11_encode(idx: u32) -> Result<(u8, u16)> {
    let entry = HCOD11
        .get(idx as usize)
        .ok_or(Error::SpectralCodebookIndexOutOfRange(11))?;
    Ok(*entry)
}

/// Decode one Codebook 11 Huffman codeword from `reader`, returning
/// the codeword index in `0..=288`.
///
/// The decoder is a straight prefix-match: read one bit at a time
/// (MSB-first), look it up in a flat 289-entry table. The table is
/// small enough (max codeword length 12 bits, 289 entries) that a
/// single linear scan per bit-extend is cheaper than the storage
/// and build-time cost of a multi-level lookup acceleration table.
/// Returns [`Error::UnexpectedEnd`] on reader underflow.
///
/// The codebook is a **complete** prefix code over 12 bits (Kraft
/// equality `Σᵢ 2^(12 − Lᵢ) = 4096 = 2¹²`), so any 12-bit prefix
/// fully read from `reader` is guaranteed to match exactly one
/// entry — the bottom of the loop is unreachable when `reader`
/// produces 12 bits without underflowing. A purely defensive
/// `unreachable!()` guards the loop fall-through; it is verified
/// dead by the `hcod11_is_complete` regression test that
/// exhaustively walks all `2¹²` 12-bit prefixes.
///
/// The §4.6.3.3 sign-bit suffix and the ESC sequence (when either
/// coefficient is `16`) lie outside this routine — for unsigned
/// Codebook 11 the caller consumes one sign bit per non-zero
/// coefficient after the Huffman codeword via
/// [`apply_sign_bits`](crate::spectral_codebook::apply_sign_bits)
/// and dispatches onto the
/// [`decode_esc_value`](crate::spectral_codebook::decode_esc_value)
/// bridge when the §4.6.3.3 index translation surfaces a `16` in
/// either slot.
pub fn hcod11_decode(reader: &mut BitReader<'_>) -> Result<u32> {
    let mut acc: u32 = 0;
    for len in 1..=HCOD11_MAX_LEN {
        let bit = reader.read_u32(1).map_err(|_| Error::UnexpectedEnd)?;
        acc = (acc << 1) | bit;
        for (idx, &(entry_len, entry_cw)) in HCOD11.iter().enumerate() {
            if u32::from(entry_len) == len && u32::from(entry_cw) == acc {
                return Ok(idx as u32);
            }
        }
    }
    // Unreachable: HCOD11 is a complete 12-bit prefix code. The
    // `hcod11_is_complete` regression test verifies every 12-bit
    // prefix maps to exactly one entry.
    unreachable!("HCOD11 is a complete 12-bit prefix code; the 12-bit walk must match");
}

/// Write a Codebook 11 codeword to `writer` by index.
///
/// Convenience over `hcod11_encode` + manual `write_u32`. Returns
/// [`Error::SpectralCodebookIndexOutOfRange`] for `idx > 288`. The
/// §4.6.3.3 sign-bit suffix and the ESC sequence are the caller's
/// responsibility — the suffix is one bit per non-zero coefficient
/// emitted low-frequency-first, and the ESC sequence is appended
/// after the sign bits for each coefficient whose value reaches the
/// `16` flag.
pub fn hcod11_write(writer: &mut BitWriter, idx: u32) -> Result<()> {
    let (len, cw) = hcod11_encode(idx)?;
    writer.write_u32(u32::from(cw), u32::from(len));
    Ok(())
}

