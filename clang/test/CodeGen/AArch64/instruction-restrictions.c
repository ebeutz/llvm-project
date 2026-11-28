// REQUIRES: aarch64-registered-target
// RUN: rm -rf %t && split-file %s %t
// RUN: %clang --target=aarch64-linux-gnu -O2 -S -o - %t/test.c \
// RUN:   -minstruction-restrictions=%t/restrictions.json | FileCheck %s
// RUN: not %clang --target=aarch64-linux-gnu -O2 -S -o /dev/null -g %t/bad.c \
// RUN:   -minstruction-restrictions=%t/restrictions.json 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ERR

//--- restrictions.json
{
  "forbidden-instructions": ["sdiv", "mul", "rbit", "svc"],
  "forbidden-registers": [ { "instruction": ["ldr", "ldur"], "registers": ["x0"] } ]
}

//--- test.c
// CHECK-LABEL: divide:
// CHECK-NOT:     sdiv
// CHECK:         b __divsi3
int divide(int a, int b) { return a / b; }

// "mul" (an alias of madd) is avoided with smull.
// CHECK-LABEL: multiply:
// CHECK-NOT:     mul{{[[:space:]]}}
// CHECK:         smull
int multiply(int a, int b) { return a * b; }

// x0 may not be used by ldr or ldur: this aligned load becomes a
// load-acquire (a stronger ordering).
// CHECK-LABEL: load:
// CHECK:         ldar x0, [x0]
// CHECK-NEXT:    ret
long load(long *p) { return *p; }

//--- bad.c
// rbit has no replacement; neither has svc in inline assembly.
int ctz(int a) {
  return __builtin_ctz(a);
}
void sys(void) {
  __asm__ volatile("svc #0");
}
// ERR-DAG: bad.c:3:10: error: cannot avoid emitting 'rbit w8, w0': instruction 'rbit' (RBITWr) is forbidden by the instruction restrictions in '{{.*}}restrictions.json'
// ERR-DAG: bad.c:6:20: error: cannot avoid emitting 'svc #0': instruction 'svc' (SVC) is forbidden
