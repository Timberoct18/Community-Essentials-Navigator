# Community Essentials Navigator — Data Notes

## What is in `resources.csv`?

The file contains 20 starter food-shelf listings for a limited Twin Cities pilot. Most entries come from The Food Group's Find Help directory. A small number use the organization's own website or the Minnesota state resource directory where more current, direct details were available.

## Important verification notice

This is **starter data, not a fully validated live directory**.

- `last_checked` is the date this starter file was assembled/reviewed (2026-12-07). It does **not** mean each organization independently confirmed its details on that date.
- `verification_status` identifies whether a record comes from an organization's own website, a state directory, or only The Food Group's directory.
- Hours, appointment rules, phone numbers, service areas, and availability can change. Confirm details with the organization before relying on a listing or visiting.
- A known example: the current CES website describes an appointment-based schedule that differs from the hours in The Food Group directory. The CSV uses CES's own website.
- The North St Paul Area Food Shelf listing contains an apparent inconsistency in its Tuesday hours. Those hours are intentionally blank; call the provider to confirm.
- Some fields are blank because a value was not established from the source. Do not fill blanks with guesses.

## Before inviting real users

Review all records, preferably against each provider's own website or by calling the organization. Do not describe any listing as guaranteed open or as having food available now. Display the source link and a reminder to confirm current hours and appointment requirements.

## Updating the data

To add a resource, add one new row to `resources.csv` and assign a new unique `id` (for example, `FS021`). Keep the same column names. Use ISO dates (`YYYY-MM-DD`) for `last_checked`.

## Source directories

The Food Group Find Help Map: https://www.thefoodgroupmn.org/find-food/

Minnesota Department of Health food help page: https://www.health.mn.gov/people/wic/foodhelp.html
