# Six held-out product matches

These are deliberately chosen examples from the 2,000-query validation split. All six gold items reached the top-100 pool and passed every pair-scoring gate. BM25 and C8 ranks use the full catalog. The cross-encoder rank uses its complete 100-candidate development scores. The fitted ranker uses only the eligible scores. The rival is the highest-ranked incorrect item. Each cue is a catalog token followed by the number of the five reviews containing it. These overlaps suggest explanations but do not establish which tokens caused a score.

## Success · dense recovery

The gold for query `TR10830` was **I15373** (KRUPS XP4600 Silver Art Collection Pump Espresso Machine with KRUPS Precise Tamp Technology and Stainless Steel Housing, Silver). Its strongest rival was **I37720** (KRUPS XP5240 Pump Espresso Machine with KRUPS Precise Tamp Technology and Stainless Steel Housing, Silver).

BM25 ranked the gold 24, C8 ranked it 1 and BERT ranked it 8. The joint ranker placed it at 1 before global matching. It finished at **1**.

- Gold-only cues — maker (3/5), use (3/5), xp4600 (1/5), chrome (1/5)
- Shared cues — machine (5/5), krups (4/5), espresso (4/5), 15 (3/5)
- Rival-only cues — easy (3/5), cup (2/5), break (1/5), ideal (1/5)

The bi-encoder retrieved this item even though the lexical baseline missed the cut. The final model retained it. Across all catalog terms, 4 of five reviews contain a term unique to the gold in this pair and 3 contain one unique to the rival. The title token sets have Jaccard similarity 0.733.

## Success · lexical recovery

The gold for query `TR05670` was **I24346** (Heavy duty 304 Stainless Steel Meat Injector Kit with 2-oz Large Capacity Barrel with 3 commercial Marinade Needles). Its strongest rival was **I19748** (MERCIER Stainless Steel Heavy Duty Meat marinade Injector with 2-oz Large Capacity Barrel and 3 Marinade Needles).

BM25 ranked the gold 4, C8 ranked it 70 and BERT ranked it 2. The joint ranker placed it at 6 before global matching. It finished at **6**.

- Gold-only cues — clean (2/5), commercial (1/5), good (1/5), like (1/5)
- Shared cues — needles (2/5), injector (1/5), ring (1/5), break (1/5)
- Rival-only cues — comes (2/5), plunger (1/5), want (1/5), right (1/5)

Exact wording helped BM25 retrieve the correct item. Combining signals recovered a product that the standalone bi-encoder missed. Across all catalog terms, 4 of five reviews contain a term unique to the gold in this pair and 3 contain one unique to the rival. The title token sets have Jaccard similarity 0.765.

## Success · reranking recovery

The gold for query `TR11614` was **I02326** (Fuyoda Replacement Parts Accessories for iRobot Roomba i3 i3+ i4 i6 i6+ i7 i7+ i8 i8+J7 J8 /Plus E5 E6 E7 I,E &J Series Vacuum Cleaner 10 Filters,10 Edge-sweeping side brushes,2 Sets of Roller Brushes). Its strongest rival was **I16697** (Replacement Parts Accessories for irobot Roomba i1+ i7 i7+ i3+ i4+ i6+ i8+ J7+ Plus I & J Plus Series Vacuum Cleaner Inclue 2 Roller Brushes & 4 Filters & 4 Side Brushes & 4 Vacuum Bags).

BM25 ranked the gold 17, C8 ranked it 17 and BERT ranked it 4. The joint ranker placed it at 3 before global matching. It finished at **3**.

- Gold-only cues — need (2/5), perfectly (1/5), tools (1/5), use (1/5)
- Shared cues — irobot (3/5), parts (3/5), roomba (2/5), brushes (2/5)
- Rival-only cues — just (2/5), great (2/5), results (1/5), hand (1/5)

Both independent retrieval signals missed the top ten. The cross-encoder placed the gold in range when it could compare query and product jointly. Across all catalog terms, 4 of five reviews contain a term unique to the gold in this pair and 4 contain one unique to the rival. The title token sets have Jaccard similarity 0.619.

## Failure · near miss

The gold for query `TR06944` was **I11239** (AIJADESK Nightstand, Side Table, End Table with Charging Station Flip Top Drawers and USB Ports, for Living Room, Bedroom Small Spaces, Rustic Brown). Its strongest rival was **I18073** (Seventable End Table with Charging Station & USB Ports, Narrow Side Table for Living Room, Nightstand with Storage Shelf 2-Tier Sofa Table for Bedroom Rustic Brown).

BM25 ranked the gold 53, C8 ranked it 7 and BERT ranked it 29. The joint ranker placed it at 12 before global matching. It finished at **11**.

- Gold-only cues — fit (2/5), assembly (1/5), needs (1/5), small (1/5)
- Shared cues — sturdy (3/5), table (2/5), room (2/5), usb (1/5)
- Rival-only cues — screws (2/5), outlets (1/5), night (1/5), stand (1/5)

The correct product reached the candidate pool and narrowly missed the cutoff. Small differences in the competing products matter here. Across all catalog terms, 3 of five reviews contain a term unique to the gold in this pair and 3 contain one unique to the rival. The title token sets have Jaccard similarity 0.500.

## Failure · lost lexical hit

The gold for query `TR15638` was **I03399** (Air Fryer Disposable Paper Liner, SUEMUZI 100 PCS Non-Stick Parchment Paper 7.9 Inch Air Fryer Liners Oil-proof Waterproof Baking Paper Cooking Paper for Fryers Basket Frying Pan Microwave Oven). Its strongest rival was **I45032** (SULLINS 100 Pcs Air Fryer Liners, Disposable Paper Liner for 5 to 8 Qt Basket, 7.9-inches Air Fryer Parchment Paper for Air Fryer Basket, Unbleached, Non-stick, Oil-proof Round Air Fryer Liners).

BM25 ranked the gold 9, C8 ranked it 27 and BERT ranked it 26. The joint ranker placed it at 13 before global matching. It finished at **13**.

- Gold-only cues — time (2/5), make (2/5), fryers (1/5), holes (1/5)
- Shared cues — liners (5/5), fryer (5/5), air (5/5), food (5/5)
- Rival-only cues — like (3/5), grease (2/5), saves (1/5), pack (1/5)

The lexical baseline already had a hit. The final ranking gave too much weight to alternative evidence for this query. Across all catalog terms, 4 of five reviews contain a term unique to the gold in this pair and 4 contain one unique to the rival. The title token sets have Jaccard similarity 0.500.

## Failure · within-pool confusion

The gold for query `TR04816` was **I44021** (12 Pack Stackable Shoe Boxes Plastic Storage Bins, Sneaker Container with Clear Lids, Closet Organizer by Hommtina (Black)). Its strongest rival was **I08788** (6 Pack XL Shoe Storage Boxes Shoe Organizer For Closet, Shoe Boxes Clear Plastic Stackable, Sneaker Storage Shoe Containers, Shoe Box Storage Containers, Clear Shoe Boxes Stackable Storage Bins).

BM25 ranked the gold 19, C8 ranked it 20 and BERT ranked it 22. The joint ranker placed it at 17 before global matching. It finished at **17**.

- Gold-only cues — sturdy (2/5), pictures (1/5), assemble (1/5), makes (1/5)
- Shared cues — boxes (2/5), shoe (1/5), closet (1/5), box (1/5)
- Rival-only cues — hit (1/5), pay (1/5), video (1/5), instructions (1/5)

All three individual methods missed the cutoff despite candidate coverage. A wider pool alone cannot fix this ordering error. Across all catalog terms, 4 of five reviews contain a term unique to the gold in this pair and 4 contain one unique to the rival. The title token sets have Jaccard similarity 0.579.
