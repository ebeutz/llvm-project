; Test -aarch64-instruction-restrictions: forbidden instructions, immediates
; and registers are avoided where possible, and diagnosed otherwise.

; RUN: rm -rf %t && split-file %s %t
; RUN: llc -mtriple=aarch64-linux-gnu -verify-machineinstrs \
; RUN:   -aarch64-instruction-restrictions=%t/restrictions.json \
; RUN:   < %t/test.ll | FileCheck %s
; RUN: llc -mtriple=aarch64-linux-gnu -verify-machineinstrs -O0 \
; RUN:   -aarch64-instruction-restrictions=%t/restrictions.json \
; RUN:   < %t/div.ll | FileCheck %s --check-prefix=DIV
; RUN: llc -mtriple=aarch64-linux-gnu -verify-machineinstrs -O0 -global-isel=0 \
; RUN:   -aarch64-instruction-restrictions=%t/restrictions.json \
; RUN:   < %t/div.ll | FileCheck %s --check-prefix=DIV
; RUN: llc -mtriple=aarch64-linux-gnu -verify-machineinstrs \
; RUN:   -aarch64-instruction-restrictions=%t/restrictions.json \
; RUN:   < %t/div.ll | FileCheck %s --check-prefix=DIV
; RUN: llc -mtriple=aarch64-linux-gnu -verify-machineinstrs -global-isel \
; RUN:   -aarch64-instruction-restrictions=%t/restrictions.json \
; RUN:   < %t/div.ll | FileCheck %s --check-prefix=DIV
; RUN: llc -mtriple=aarch64-linux-gnu -verify-machineinstrs \
; RUN:   -aarch64-instruction-restrictions=%t/reserved.json \
; RUN:   < %t/reserved.ll | FileCheck %s --check-prefix=RESERVED
; RUN: not llc -mtriple=aarch64-linux-gnu \
; RUN:   -aarch64-instruction-restrictions=%t/no-rbit.json \
; RUN:   < %t/rbit.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR

;--- restrictions.json
{
  "version": 1,
  "forbidden-instructions": ["ldp", "stp", "sdiv", "UDIVWr", "UDIVXr"],
  "forbidden-immediates": [
    { "instruction": ["add", "adds"], "values": [4096], "ranges": [[16, 31]] },
    { "instruction": ["ldr", "ldur"], "values": [8] },
    { "instruction": "sub", "values": ["0x50"] }
  ],
  "forbidden-registers": [
    { "instruction": "blr", "registers": ["x8", "x9", "x10"] },
    { "instruction": ["str", "stur"], "registers": ["x1"] }
  ]
}

;--- no-rbit.json
{ "forbidden-instructions": ["rbit"] }

;--- reserved.json
{ "forbidden-registers": [ { "instruction": "*", "registers": ["x8", "x9", "x10"] } ] }

;--- test.ll
declare void @use(ptr)

; The callee-saved register spills and reloads are not paired, "sub sp, #80"
; is a pre-indexed store of xzr (which keeps SP aligned), and the indirect call
; does not use x8-x10.
define i64 @frame(ptr %fn, ptr %p) {
; CHECK-LABEL: frame:
; CHECK-NOT:     {{stp|ldp}}
; CHECK:         str xzr, [sp, #-80]!
; CHECK-NEXT:    str x30, [sp, #48]
; CHECK-NOT:     {{stp|ldp}}
; CHECK:         blr {{x([0-7]|1[1-9]|2[0-9]|30)$}}
; CHECK-NOT:     {{stp|ldp}}
; CHECK:         ldr x30, [sp, #48]
; CHECK-NEXT:    add sp, sp, #80
; CHECK-NEXT:    ret
  %a = alloca [48 x i8]
  call void @use(ptr %a)
  call void %fn(ptr %p)
  %v = load i64, ptr %a
  ret i64 %v
}

; Offsets of 8 are materialized and use the register offset form.
define i64 @load_offset(ptr %p) {
; CHECK-LABEL: load_offset:
; CHECK:         mov [[OFF:x[0-9]+]], #8
; CHECK-NEXT:    ldr [[V:x[0-9]+]], [x0, [[OFF]]]
; CHECK-NEXT:    ldr {{x[0-9]+}}, [x0, #16]
; CHECK-NOT:     ldp
; CHECK:         ret
  %p1 = getelementptr i64, ptr %p, i64 1
  %p2 = getelementptr i64, ptr %p, i64 2
  %a = load i64, ptr %p1
  %b = load i64, ptr %p2
  %s = add i64 %a, %b
  ret i64 %s
}

; "add #16" and "add #4096" are materialized into a register.
define i64 @add_imm(i64 %a, i64 %b) {
; CHECK-LABEL: add_imm:
; CHECK:         mov [[T1:x[0-9]+]], #16
; CHECK-NEXT:    add {{x[0-9]+}}, x0, [[T1]]
; CHECK:         mov [[T2:x[0-9]+]], #4096
; CHECK-NEXT:    add {{x[0-9]+}}, x1, [[T2]]
; CHECK-NOT:     add{{s?}} {{.*}}#16
; CHECK-NOT:     add{{s?}} {{.*}}#1, lsl #12
; CHECK:         ret
  %x = add i64 %a, 16
  %y = add i64 %b, 4096
  %r = mul i64 %x, %y
  ret i64 %r
}

; "add #15" and "add #32" are allowed.
define i64 @add_allowed(i64 %a, i64 %b) {
; CHECK-LABEL: add_allowed:
; CHECK:         add x8, x0, #15
; CHECK-NEXT:    add x9, x1, #32
  %x = add i64 %a, 15
  %y = add i64 %b, 32
  %r = mul i64 %x, %y
  ret i64 %r
}

; x1 may not be stored with str or stur: this aligned store becomes a
; store-release (a stronger ordering).
define void @store_reg(ptr %p, i64 %v) {
; CHECK-LABEL: store_reg:
; CHECK:         stlr x1, [x0]
; CHECK-NEXT:    ret
  store i64 %v, ptr %p
  ret void
}

;--- div.ll
define i64 @div(i64 %a, i64 %b, i32 %c, i32 %d) {
; DIV-LABEL: div:
; DIV-NOT:     {{^\s+[su]div}}
; DIV:         bl __divdi3
; DIV-NOT:     {{^\s+[su]div}}
; DIV:         bl __u{{div|mod}}si3
; DIV-NOT:     {{^\s+[su]div}}
; DIV:         ret
  %x = sdiv i64 %a, %b
  %y = urem i32 %c, %d
  %z = zext i32 %y to i64
  %r = add i64 %x, %z
  ret i64 %r
}

;--- reserved.ll
; Registers forbidden for every instruction are never allocated.
define i64 @reserved(i64 %a, i64 %b, i64 %c, i64 %d, ptr %p) {
; RESERVED-LABEL: reserved:
; RESERVED-NOT:   {{[xw](8|9|10)\b}}
; RESERVED:       ret
  %v0 = load i64, ptr %p
  %q1 = getelementptr i64, ptr %p, i64 1
  %v1 = load i64, ptr %q1
  %q2 = getelementptr i64, ptr %p, i64 2
  %v2 = load i64, ptr %q2
  %x = mul i64 %a, %v0
  %y = mul i64 %b, %v1
  %z = mul i64 %c, %v2
  %s0 = add i64 %x, %y
  %s1 = add i64 %s0, %z
  %s2 = add i64 %s1, %d
  ret i64 %s2
}

;--- rbit.ll
; There is no rewrite for rbit (bit reverse), so this is an error.
define i32 @ctz(i32 %a) {
; ERR: error: <unknown>:0:0: in function ctz i32 (i32): cannot avoid emitting 'rbit w8, w0': instruction 'rbit' (RBITWr) is forbidden by the instruction restrictions in '{{.*}}no-rbit.json'
  %r = call i32 @llvm.cttz.i32(i32 %a, i1 false)
  ret i32 %r
}
