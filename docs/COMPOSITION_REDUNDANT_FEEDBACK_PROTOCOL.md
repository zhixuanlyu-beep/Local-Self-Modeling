# Frozen repair: how much redundancy makes a one-shot delivery certifiable?

Reuse the existing paired online-delivery universe and one-error case. Each
action has one true emission. At the same event, expose two or three separate
reports of that one emission, both/all tied to it. No new control actions,
reset or delayed stops are added. Permit at most one incorrect report bit
across all reports in the entire run; count actions, not report bits, in the
worst-case control budget and report both budgets explicitly. Evaluate exact
belief reachability for two reports. For three reports, majority recovers each
true emission; nevertheless replay the paired scores to distinguish guaranteed
recovery from any earlier termination possible by observing the individual
error pattern. This is not robustness to an upstream/correlated change shared
by all sensors, nor to a stuck faulty interface or a distinct reported event.

Compare per-case minimal command depth and impossible pairs for 1/2/3 reports.
A mixed pair of reports can arise from either truth with one error. For a
one-shot opportunity, if a disagreement occurs exactly at delivery, it may
therefore be impossible to certify **now**, even with two sensors. Verify
rather than assume that the same witness survives.
