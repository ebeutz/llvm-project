; Restrictions on branches and calls are avoided by the AsmPrinter (after
; branch relaxation), which may create new labels.

; RUN: rm -rf %t && split-file %s %t
; RUN: llc -mtriple=aarch64-linux-gnu -verify-machineinstrs \
; RUN:   -aarch64-instruction-restrictions=%t/branches.json < %t/test.ll \
; RUN:   | FileCheck %s --check-prefixes=CHECK,STATIC '--implicit-check-not={{[[:space:]](b|b\.[a-z]+|cbz|cbnz|bl|ret)[[:space:]]}}'
; RUN: llc -mtriple=aarch64-linux-gnu -verify-machineinstrs -relocation-model=pic \
; RUN:   -aarch64-instruction-restrictions=%t/branches.json < %t/test.ll \
; RUN:   | FileCheck %s --check-prefixes=CHECK,PIC '--implicit-check-not={{[[:space:]](b|b\.[a-z]+|cbz|cbnz|bl|ret)[[:space:]]}}'

;--- branches.json
{ "forbidden-instructions": ["b", "b.cond", "cbz", "cbnz", "bl", "ret"] }

;--- test.ll
declare void @ext(i32)

define i32 @br(i32 %a, i32 %b) {
; CHECK-LABEL: br:
; cbz w0, .LBB0_3: test (w0 | -w0) >> 31 with tbz
; CHECK:         neg w8, w0
; CHECK-NEXT:    orr w8, w8, w0
; CHECK-NEXT:    orr w8, wzr, w8, lsr #31
; CHECK-NEXT:    tbz w8, #0, .LBB0_3
; b.gt .LBB0_5: cset and tbnz
; CHECK:         cset [[C:w[0-9]+]], gt
; CHECK-NEXT:    tbnz [[C]], #0, .LBB0_5
; b .LBB0_4: tbz of the zero register
; CHECK:         tbz wzr, #0, .LBB0_4
; bl ext: set the return address and branch through x16
; STATIC:        adrp x16, ext
; STATIC-NEXT:   add x16, x16, :lo12:ext
; PIC:           adrp x16, :got:ext
; PIC-NEXT:      ldr x16, [x16, :got_lo12:ext]
; CHECK-NEXT:    adr x30, [[RET:.Ltmp[0-9]+]]
; CHECK-NEXT:    br x16
; CHECK-NEXT:  [[RET]]:
; ret: br x30 (there is no branch target enforcement)
; CHECK:         br x30
entry:
  %c = icmp eq i32 %a, 0
  br i1 %c, label %t, label %f
t:
  call void @ext(i32 1)
  br label %e
f:
  %c2 = icmp sgt i32 %a, %b
  br i1 %c2, label %e, label %g
g:
  call void @ext(i32 2)
  br label %e
e:
  %r = phi i32 [1, %t], [2, %f], [3, %g]
  ret i32 %r
}

; A tail call.
define void @tail(i32 %a) {
; CHECK-LABEL: tail:
; STATIC:        adrp x16, ext
; STATIC-NEXT:   add x16, x16, :lo12:ext
; PIC:           adrp x16, :got:ext
; PIC-NEXT:      ldr x16, [x16, :got_lo12:ext]
; CHECK-NEXT:    br x16
  tail call void @ext(i32 %a)
  ret void
}
