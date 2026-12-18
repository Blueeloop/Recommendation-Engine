# Cold-Start Discussion

## What cold start means
- **User cold start:** new user with little/no interaction history; collaborative signals unavailable.
- **Item cold start:** new item with few/no ratings; CF/MF cannot learn its latent representation.

## MovieLens 100K snapshot
- Users with <5 ratings in train: 0 (dataset enforces >=20 ratings/user).
- Items with <5 ratings in train: 331 / 1679 (long-tail).

## Mitigations
- Use content/metadata models (genres, tags, descriptions) for new items.
- Use popularity/curated lists for brand-new users, then transition to personalized models.
- Hybrid approaches: blend content scores with CF/MF as interactions accumulate.
- Collect lightweight onboarding signals (preferences) to bootstrap user profiles.
