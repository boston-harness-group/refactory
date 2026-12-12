# java_repro_test

Writes one new JUnit 5 test class that fails on a Maven project's code as it is today
because of the bug you describe, and changes nothing else. The tool itself is Python; the
repository it works on is Java. A test counts only when it uses the project's own classes
(under `src/main/java`), declares none of them itself, and fails by a JUnit assertion: a
test that does not compile, throws another exception or passes is not a reproduction, and
the run tries again with what Maven said. The verdict is read from Maven's own test report
(`target/surefire-reports`), never from its exit code, which is 1 for a failed assertion
and for code that did not compile alike.

Give it the fix too (`fix_patch`) and it checks the bug the strong way: the test must also
pass once the fix is applied, and a fix already in the code ends the run, before any model
call, with the honest result "not reproducible". Without a fix, a test that keeps passing
on today's code ends the run as "not reproducible" too, never as a reproduction.

## How to run it

From the project folder, or any folder inside it (refactory finds the package in the
project's `.factory/packages/`):
`refactory run java_repro_test/write_junit_test --knob target=<repository> --knob bug=<what is wrong>`

- `target`: the Maven project (the folder with `pom.xml`) with the bug. It is only read:
  the run works in its own copy.
- `bug`: the bug, in your words, e.g. "Calc.add(2, 3) returns -1".
- `fix_patch`: optional, a patch (as `git diff` writes it) that fixes the bug.
- `test_class`: the new test class by its full name (default `ReproTest`, which goes to
  `src/test/java/ReproTest.java`; `com.example.ReproTest` goes to its package's folder).

It needs Maven (`mvn`) on `PATH` and a full JDK (`JAVA_HOME`, or the `java` on `PATH`):
a Java runtime without a compiler is refused at the start, in those words. It also needs
the network: each run starts with an empty
Maven repository in its own folder, so Maven downloads its plugins and the project's
dependencies (the package declares `NETWORK = True`).

## Outputs

Each run writes to its run folder, `.factory/interactive/java_repro_test-write_junit_test/`
in the project unless `--workdir` names another: `result/changes.patch` (the new test, to
apply with `git apply`), the test itself under `result/files/`, `result.json` (with the
command that applies the patch), `result/claim-before.json` (the test on today's code),
`result/claim-after.json` and `result/claim.json` with a fix, and `verdict.json`. Its
score is 1 for a reproducing test (`resolved` with a fix, `reproduced` without), 0 for
"not reproducible".

## Limits

Without a fix it cannot show the test fails *because of this bug*: only that it fails by
an assertion and names the project's code. Give the fix when you have one. Whether the
test is tied to the code is read from its text, not by a Java parser. It runs Maven only
(no Gradle), the project's default build, one module, and JUnit through Surefire. It
writes one test class and does not fix the bug.
