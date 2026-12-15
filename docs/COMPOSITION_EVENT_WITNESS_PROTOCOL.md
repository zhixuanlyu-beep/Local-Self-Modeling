# Frozen end-to-end audit: wrong value versus wrong event

Use the same 3,480 paired no-reset menus. Freeze the majority controller's
noiseless optimal strategy before testing, and replay it through a trace-only
interface. The fixture stores transition laws privately in its own object;
the controller receives only three reports and the issued event ordinal.
The scorer separately checks the true final emission and menu eligibility.
This is a software surrogate, not a blind physical validation.

For each world, sweep every action index up to the policy's zero-fault
worst-case depth (faults after a run stops are explicitly counted as
unreached). Compare clean, one selected report inverted, a shared upstream
inversion before fanout, and all reports for the previous event attached to
the current request. For stale data, compare checking the event ordinal to
ignoring it. No wall clock is needed. Count correctly confirmed, false
confirmation, and abstention separately. Record the actual trajectory for a
false confirmation when found. The event check does not authenticate an ID
or solve a shared upstream bit error.
