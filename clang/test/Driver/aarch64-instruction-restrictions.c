// Test that -minstruction-restrictions= is forwarded to the AArch64 backend.

// RUN: rm -rf %t && mkdir %t && echo '{}' > %t/restrictions.json
// RUN: %clang --target=aarch64-linux-gnu -minstruction-restrictions=%t/restrictions.json \
// RUN:   -### -c %s 2>&1 | FileCheck %s --check-prefix=FORWARD
// RUN: %clang --target=arm64-apple-macos -minstruction-restrictions=%t/restrictions.json \
// RUN:   -### -c %s 2>&1 | FileCheck %s --check-prefix=FORWARD
// RUN: not %clang --target=aarch64-linux-gnu -minstruction-restrictions=%t/missing.json \
// RUN:   -### -c %s 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: %clang --target=aarch64-linux-gnu -minstruction-restrictions=%t/restrictions.json \
// RUN:   -flto -fuse-ld=lld -### %s 2>&1 | FileCheck %s --check-prefix=LTO
// RUN: not %clang --target=x86_64-linux-gnu -minstruction-restrictions=%t/restrictions.json \
// RUN:   -### -c %s 2>&1 | FileCheck %s --check-prefix=OTHER

// FORWARD: "-cc1"
// FORWARD-SAME: "-mllvm" "-aarch64-instruction-restrictions={{.*}}restrictions.json"

// LTO: ld.lld
// LTO-SAME: "-plugin-opt=-aarch64-instruction-restrictions={{.*}}restrictions.json"

// MISSING: error: no such file or directory: '{{.*}}missing.json'

// OTHER: error: unsupported option '-minstruction-restrictions=' for target 'x86_64-linux-gnu'
// OTHER-NOT: "-aarch64-instruction-restrictions=
