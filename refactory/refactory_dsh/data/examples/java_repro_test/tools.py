"""What this package needs that is not Python: Maven, and through it a JDK.

Read by the registry by path, before the package is imported (`refactory_dsh.toolchain`).
The build runs with what the machine has; nothing is installed for it. A run's check
starts from a clean environment, so the variables the build finds its JDK through are
declared here, where the real environment is visible, and carried into it: `JAVA_HOME`,
and for a project that picks a JDK per Java version through variables of its own (a
Maven toolchain, Gradle's `org.gradle.java.installations.fromEnv`), those variables,
listed in `JDK_VARIABLES`. Whether the JDK has a compiler is checked where the build
starts (`ops.toolchain_problem`): a Java runtime alone is on `PATH` like a JDK.
"""

from __future__ import annotations

import os

from refactory_dsh.toolchain import Tool

#: The variables this project's build reads to find its JDKs.
JDK_VARIABLES = ("JAVA_HOME",)

TOOLS: tuple[Tool, ...] = (
    Tool(
        name="maven",
        kind="binary",
        probe="mvn",
        install="install Apache Maven 3.9 or later (https://maven.apache.org/install.html) "
                "and a full JDK, and put `mvn` on PATH",
        why="it builds the project and runs its tests",
        env=tuple((name, os.environ[name]) for name in JDK_VARIABLES if os.environ.get(name)),
    ),
)
