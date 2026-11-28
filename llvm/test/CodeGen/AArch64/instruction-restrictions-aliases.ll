; Restrictions on assembler aliases: "mov", "cmp", "lsl", "mul", "cset" and
; "csel" are matched against how instructions are printed, and avoided.

; RUN: rm -rf %t && split-file %s %t
; RUN: llc -mtriple=aarch64-linux-gnu -verify-machineinstrs \
; RUN:   -aarch64-instruction-restrictions=%t/aliases.json < %t/test.ll \
; RUN:   | FileCheck %s '--implicit-check-not={{[[:space:]](mov|cmp|lsl|mul|cset|csel)[[:space:]]}}'

;--- aliases.json
{ "forbidden-instructions": ["mov", "cmp", "lsl", "mul", "cset", "csel"] }

;--- test.ll
; A 64-bit multiply from 32x32->64 multiply-adds; "cmp" writes a scratch
; register instead of xzr ("subs x9, ..."); "cset" is a csinc whose operands
; are not both the zero register.
define i64 @f(i64 %a, i64 %b, i64 %c) {
; CHECK-LABEL: f:
; CHECK:         lsr x9, x0, #32
; CHECK-NEXT:    lsr x10, x1, #32
; CHECK-NEXT:    umull x9, w9, w1
; CHECK-NEXT:    umaddl x9, w0, w10, x9
; CHECK-NEXT:    orr x9, xzr, x9, lsl #32
; CHECK-NEXT:    umull x10, w0, w1
; CHECK-NEXT:    add x8, x10, x9
; CHECK-NEXT:    subs x9, x0, x2
; CHECK-NEXT:    and w10, wzr, wzr
; CHECK-NEXT:    csinc w9, wzr, w10, ge
; CHECK-NEXT:    orr x0, x9, x8, lsl #3
; CHECK-NEXT:    ret
  %m = mul i64 %a, %b
  %s = shl i64 %m, 3
  %cmp = icmp slt i64 %a, %c
  %z = zext i1 %cmp to i64
  %r = add i64 %s, %z
  ret i64 %r
}

; A 32-bit multiply via smull; csel via csinc of the else value minus one.
define i32 @g(i32 %a, i32 %b) {
; CHECK-LABEL: g:
; CHECK:         smull x8, w0, w1
; CHECK-NEXT:    add w8, w8, #0
; CHECK-NEXT:    subs w9, w8, #0
; CHECK-NEXT:    sub w8, w1, #1
; CHECK-NEXT:    csinc w0, w0, w8, eq
; CHECK-NEXT:    ret
  %m = mul i32 %a, %b
  %c = icmp eq i32 %m, 0
  %r = select i1 %c, i32 %a, i32 %b
  ret i32 %r
}
