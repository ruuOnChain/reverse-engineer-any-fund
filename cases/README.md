# Case files

A case file is one investigation of one real fund, written so that someone else can repeat it and disagree. This folder is the collection. It is empty on purpose: the project
does not ship claims about real funds that readers cannot check. **Yours can be the first.**

## Rules

1. **Public information only.** Name the source of the returns or filings. No leaked letters, no data you agreed not to share.
2. **Write the expectation first.** State what you think the fund does *before* you run the engine. Being wrong is welcome.
3. **Include the doubts.** Placebo p-value, stand-ins, flags, and the clone's record in unseen months.
4. **Do not commit licensed data.** Link to it. A dossier's JSON contains results and no prices.
5. **Describe funds, do not accuse them.** A red flag is a question. "Returns are smoothed" is a finding. "They are cheating" is not.

## Format

Copy [TEMPLATE.md](TEMPLATE.md) to `cases/<fund>-<year>.md`, and add the JSON from `anyfund investigate ... --json`.

## Good first cases

Funds with long public records and simple mandates: listed managed-futures funds, risk-parity mutual funds, "hedge fund replication" ETFs, smart-beta ETFs. For an ETF with a published
rulebook you can *check the answer*, which makes it the best test of the engine there is.
