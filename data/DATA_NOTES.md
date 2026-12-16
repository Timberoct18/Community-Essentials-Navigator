# Community Essentials Navigator — Data Notes

## What is in `resources.csv`?

The file contains a manually maintained snapshot of 64 free-food resources for the seven-county Twin Cities metropolitan area. The original 20 records remain unchanged. My final project "explansion" adds 15 prepared-meal locations, 1 grocery-distribution location, and 28 food-shelf listings.

The category counts are:

- `food_shelf`: 48
- `free_meal`: 15
- `mobile_distribution`: 1
- `other_food_assistance`: 0

Most original entries come from The Food Group's Find Help directory. Additional 2026 expansion sources are the public MetroGIS Twin Cities Food Resource Map and the Loaves & Fishes community-meal directory.

## Important verification notice

This is **starter data, not a fully validated live directory**.

- `last_checked` is the date a record was assembled or reviewed in this manually maintained snapshot. It does **not** mean each organization independently confirmed its details on that date.
- `verification_status` identifies whether a record comes from an organization's own website, a state directory, or only The Food Group's directory.
- `metro_gis_directory_only` means the record was selected from the public MetroGIS Twin Cities Food Resource Map and was not independently confirmed with the provider.
- `loaves_and_fishes_directory` means the record was obtained from the Loaves & Fishes community-meal directory and was not independently confirmed with the provider.
- Other unknown or future status values have a generic, cautionary fallback in the application rather than being presented as provider confirmation.
- Hours, appointment rules, phone numbers, service areas, and availability can change. Confirm details with the organization before relying on a listing or visiting.
- A known example: the current CES website describes an appointment-based schedule that differs from the hours in The Food Group directory. The CSV uses CES's own website.
- The North St Paul Area Food Shelf listing contains an apparent inconsistency in its Tuesday hours. Those hours are intentionally blank; call the provider to confirm.
- Some fields are blank because a value was not established from the source. Do not fill blanks with guesses.

## Updating the data

To add a resource, add one new row to `resources.csv` and assign a new unique `id`. Keep the exact existing 15-column structure. Use `YYYY-MM-DD` for `last_checked`, preserve ZIP codes as text, avoid duplicate addresses or programs, and use only `food_shelf`, `free_meal`, `mobile_distribution`, or `other_food_assistance` for `resource_type`. Confirm location and eligibility details from the provider or a reliable official directory before adding the record.

This CSV is a manually maintained snapshot. It does not synchronize with or automatically update when the original directories change. Hours, appointments, service areas, phones, and availability can become outdated. The resource information is not guaranteed to be current.

## Source directories

The Food Group Find Help Map: https://www.thefoodgroupmn.org/find-food/

MetroGIS Twin Cities Food Resource Map: https://services2.arcgis.com/527XtFVf9JKOTqu5/ArcGIS/rest/services/FullMetroFoodResources_view/FeatureServer/0

Loaves & Fishes Community Meals: https://www.loavesandfishesmn.org/find-a-community-meal-list/

Minnesota Department of Health food help page: https://www.health.mn.gov/people/wic/foodhelp.html
