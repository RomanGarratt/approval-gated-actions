# Security policy

This is a small reference implementation of a pattern, not a hardened product. It is meant to be
read, tested and adapted.

## Reporting a problem

If you find a way to make an action run without a valid approval, to make a refused suggestion
execute, or to change the audit log without `verify-log` noticing, please report it privately
through GitHub's "Report a vulnerability" button on this repository (Security tab) rather than in
a public issue. Include the smallest model output or sequence of calls that shows the problem. A
failing test case is the most useful form.

I aim to reply within a week. There is no bug bounty.

## Scope

In scope: the gate, router, approval broker, audit log and the eval harness in `src/`.

Out of scope: the sandbox task list's handlers (they are demo code), and anything listed under
"What it does not defend against" in the README.
