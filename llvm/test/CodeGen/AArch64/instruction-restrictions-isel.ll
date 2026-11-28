; Operations whose instructions are forbidden and that have no equivalent
; machine instructions are lowered to runtime library calls, with every
; instruction selector.

; RUN: rm -rf %t && split-file %s %t
; RUN: llc -mtriple=aarch64-linux-gnu -verify-machineinstrs -O0 \
; RUN:   -aarch64-instruction-restrictions=%t/isel.json < %t/test.ll | FileCheck %s
; RUN: llc -mtriple=aarch64-linux-gnu -verify-machineinstrs -O0 -global-isel=0 \
; RUN:   -aarch64-instruction-restrictions=%t/isel.json < %t/test.ll | FileCheck %s
; RUN: llc -mtriple=aarch64-linux-gnu -verify-machineinstrs -O2 \
; RUN:   -aarch64-instruction-restrictions=%t/isel.json < %t/test.ll | FileCheck %s
; RUN: llc -mtriple=aarch64-linux-gnu -verify-machineinstrs -O2 -global-isel \
; RUN:   -aarch64-instruction-restrictions=%t/isel.json < %t/test.ll | FileCheck %s

;--- isel.json
{ "forbidden-instructions": ["fadd", "fmul", "fdiv", "fneg", "madd", "smaddl",
                             "umaddl", "sdiv", "udiv"] }

;--- test.ll
define double @fp(double %a, double %b, double %c) {
; CHECK-LABEL: fp:
; CHECK-NOT:     {{fadd|fmul|fdiv|fneg}}
; CHECK:         bl __adddf3
; CHECK:         bl __muldf3
; CHECK:         bl __divdf3
; CHECK:         eor x{{[0-9]+}}, x{{[0-9]+}}, #0x8000000000000000
; CHECK-NOT:     {{fadd|fmul|fdiv|fneg}}
; CHECK:         ret
  %x = fadd double %a, %b
  %y = fmul double %x, %c
  %z = fdiv double %y, %a
  %n = fneg double %z
  ret double %n
}

define i64 @mul(i64 %a, i64 %b) {
; CHECK-LABEL: mul:
; CHECK-NOT:     {{^\s+(mul|madd)}}
; CHECK:         {{bl?}} __muldi3
  %m = mul i64 %a, %b
  ret i64 %m
}

define i64 @div(i64 %a, i64 %b, i32 %c, i32 %d) {
; CHECK-LABEL: div:
; CHECK-NOT:     {{^\s+[su]div}}
; CHECK:         bl __divdi3
; CHECK-NOT:     {{^\s+[su]div}}
; CHECK:         bl __u{{div|mod}}si3
; CHECK-NOT:     {{^\s+[su]div}}
; CHECK:         ret
  %x = sdiv i64 %a, %b
  %y = urem i32 %c, %d
  %z = zext i32 %y to i64
  %r = add i64 %x, %z
  ret i64 %r
}
