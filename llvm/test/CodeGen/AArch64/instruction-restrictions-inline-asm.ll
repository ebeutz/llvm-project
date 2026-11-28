; Instructions in inline assembly are checked too, and rewritten like any
; other; scratch registers are only taken from registers the inline asm does
; not use. Instructions that cannot be rewritten are reported at their
; location in the inline asm.

; RUN: rm -rf %t && split-file %s %t
; RUN: llc -mtriple=aarch64-linux-gnu -verify-machineinstrs \
; RUN:   -aarch64-instruction-restrictions=%t/asm.json < %t/test.ll \
; RUN:   | FileCheck %s
; RUN: not llc -mtriple=aarch64-linux-gnu -aarch64-instruction-restrictions=%t/asm.json \
; RUN:   < %t/bad.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR

;--- asm.json
{ "forbidden-instructions": ["ldp", "mov", "b.cond", "b", "svc"] }

;--- test.ll
define i64 @pair(ptr %p) {
; CHECK-LABEL: pair:
; CHECK:         //APP
; CHECK-NEXT:    ldr x8, [x0, #16]
; CHECK-NEXT:    ldr x9, [x0, #24]
; CHECK-NEXT:    //NO_APP
  %r = call { i64, i64 } asm sideeffect "ldp $0, $1, [$2, #16]", "=r,=r,r,~{memory}"(ptr %p)
  %x = extractvalue { i64, i64 } %r, 0
  %y = extractvalue { i64, i64 } %r, 1
  %s = sub i64 %x, %y
  ret i64 %s
}

; Branches to the inline asm's own local labels.
define i64 @branchy(i64 %a, i64 %b) {
; CHECK-LABEL: branchy:
; CHECK:         //APP
; CHECK-NEXT:    cmp x0, x1
; CHECK-NEXT:    cset [[C:w[0-9]+]], lt
; CHECK-NEXT:    cbnz [[C]], [[L1:.Ltmp[0-9]+]]
; CHECK-NEXT:    add x8, x0, #0
; CHECK-NEXT:    cbz xzr, [[L2:.Ltmp[0-9]+]]
; CHECK-NEXT:  [[L1]]:
; CHECK-NEXT:    add x8, x1, #0
; CHECK-NEXT:  [[L2]]:
; CHECK-NEXT:    //NO_APP
  %r = call i64 asm "cmp $1, $2\0A\09b.lt 1f\0A\09mov $0, $1\0A\09b 2f\0A1:\09mov $0, $2\0A2:", "=&r,r,r,~{cc}"(i64 %a, i64 %b)
  ret i64 %r
}

;--- bad.ll
define void @bad() {
; ERR: <inline asm>:2:2: error: cannot avoid emitting 'svc #0': instruction 'svc' (SVC) is forbidden by the instruction restrictions in '{{.*}}asm.json'
  call void asm sideeffect "nop\0A\09svc #0", ""()
  ret void
}
