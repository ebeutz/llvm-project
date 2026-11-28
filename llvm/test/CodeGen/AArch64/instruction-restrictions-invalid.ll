; Test diagnostics for invalid -aarch64-instruction-restrictions files.

; RUN: rm -rf %t && split-file %s %t
; RUN: not llc -mtriple=aarch64 -aarch64-instruction-restrictions=%t/missing.json \
; RUN:   %t/test.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=MISSING
; RUN: not llc -mtriple=aarch64 -aarch64-instruction-restrictions=%t/syntax.json \
; RUN:   %t/test.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=SYNTAX
; RUN: not llc -mtriple=aarch64 -aarch64-instruction-restrictions=%t/key.json \
; RUN:   %t/test.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=KEY
; RUN: not llc -mtriple=aarch64 -aarch64-instruction-restrictions=%t/instr.json \
; RUN:   %t/test.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=INSTR
; RUN: not llc -mtriple=aarch64 -aarch64-instruction-restrictions=%t/reg.json \
; RUN:   %t/test.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=REG
; RUN: not llc -mtriple=aarch64 -aarch64-instruction-restrictions=%t/imm.json \
; RUN:   %t/test.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=IMM
; RUN: not llc -mtriple=aarch64 -aarch64-instruction-restrictions=%t/range.json \
; RUN:   %t/test.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=RANGE
; RUN: not llc -mtriple=aarch64 -aarch64-instruction-restrictions=%t/star.json \
; RUN:   %t/test.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=STAR

; MISSING: LLVM ERROR: cannot open instruction restrictions file '{{.*}}missing.json'
; SYNTAX: LLVM ERROR: invalid instruction restrictions file '{{.*}}syntax.json': [2:0, byte={{[0-9]+}}]: Expected , or ] after array element
; KEY: LLVM ERROR: invalid instruction restrictions file '{{.*}}key.json': top level: unknown key 'forbiden-instructions' (expected 'version', 'forbidden-instructions', 'forbidden-immediates', 'forbidden-registers')
; INSTR: LLVM ERROR: invalid instruction restrictions file '{{.*}}instr.json': 'forbidden-instructions': unknown instruction 'frobnicate' (expected an assembly mnemonic such as 'ldp', an assembler alias such as 'mov', or an LLVM opcode name such as 'LDPXi')
; REG: LLVM ERROR: invalid instruction restrictions file '{{.*}}reg.json': 'forbidden-registers'[0]: unknown register 'x32'
; IMM: LLVM ERROR: invalid instruction restrictions file '{{.*}}imm.json': 'forbidden-immediates'[0]: expected 'values' and/or 'ranges'
; RANGE: LLVM ERROR: invalid instruction restrictions file '{{.*}}range.json': 'forbidden-immediates'[0]: range [5, 1] is empty
; STAR: LLVM ERROR: invalid instruction restrictions file '{{.*}}star.json': 'forbidden-instructions': '*' would forbid every instruction

;--- syntax.json
[1
;--- key.json
{ "forbiden-instructions": [] }
;--- instr.json
{ "forbidden-instructions": ["frobnicate"] }
;--- reg.json
{ "forbidden-registers": [ { "instruction": "add", "registers": ["x32"] } ] }
;--- imm.json
{ "forbidden-immediates": [ { "instruction": "add" } ] }
;--- range.json
{ "forbidden-immediates": [ { "instruction": "add", "ranges": [[5, 1]] } ] }
;--- star.json
{ "forbidden-instructions": ["*"] }
;--- test.ll
define void @f() {
  ret void
}
