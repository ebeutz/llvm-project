// REQUIRES: aarch64-registered-target
// RUN: rm -rf %t && split-file %s %t
// RUN: %clang --target=aarch64-linux-gnu -O2 -S -o - %t/test.c \
// RUN:   -minstruction-restrictions=%t/restrictions.json | FileCheck %s
// RUN: not %clang --target=aarch64-linux-gnu -O2 -S -o /dev/null -g %t/mul.c \
// RUN:   -minstruction-restrictions=%t/restrictions.json 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ERR

//--- restrictions.json
{
  "forbidden-instructions": ["sdiv", "madd"],
  "forbidden-registers": [ { "instruction": "ldr", "registers": ["x0"] } ]
}

//--- test.c
// CHECK-LABEL: divide:
// CHECK-NOT:     sdiv
// CHECK:         b __divsi3
int divide(int a, int b) { return a / b; }

// x0 may not be used by ldr at all, neither as base nor as destination.
// CHECK-LABEL: load:
// CHECK:         mov [[R:x[0-9]+]], x0
// CHECK-NEXT:    ldr [[R]], [[[R]]]
// CHECK-NEXT:    mov x0, [[R]]
long load(long *p) { return *p; }

//--- mul.c
int mul(int a, int b) {
  return a * b;
}
// ERR: mul.c:2:12: error: cannot avoid emitting 'mul w0, w1, w0': instruction 'madd' (MADDWrrr) is forbidden by the instruction restrictions in '{{.*}}restrictions.json'
