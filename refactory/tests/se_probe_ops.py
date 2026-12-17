"""Ops for the step-errors integration tests (dummy credentials only)."""
SK = "sk-" + "0123456789abcdef0123456789abcdef"
SK2 = "sk-proj-" + "FakeTestKey123ABCdef456GHIjkl789"
MSG = (
    "probe failure: credentials api key unauthorized "
    f"{SK} {SK2} https://user:p4ssw0rd@secret.example.com/api "
    "password=hunter2secret"
)


def ok(ctx):
    ctx.write_text("ok.txt", "ok\n")


def raise_top(ctx):
    raise RuntimeError(MSG)


def raise_branch(ctx):
    raise RuntimeError("branch: " + MSG)


def raise_item(ctx):
    raise RuntimeError("item: " + MSG)


def raise_optional(ctx):
    raise RuntimeError("optional: " + MSG)


def raise_once(ctx):
    """Raise on the first call, succeed on the second (for recovery tests)."""
    marker = ctx.workdir / ".refactory" / "_flaky_marker"
    if not marker.exists():
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("1")
        raise RuntimeError("flaky: " + MSG)
    ctx.write_text("ok.txt", "ok\n")
