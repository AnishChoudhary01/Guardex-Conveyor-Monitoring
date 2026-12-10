# Duplicate-box correction review

Updated main.py and regenerated the original 607-frame clip. The original input, trained model, stabilization, counting line and detection cadence are unchanged. Superseded temporary videos and inspection images were removed during cleanup; the earlier source, phase results and source-code backup remain preserved.

- Estimated crossings: **10**, previously **14**.
- Recomputed clip-median belt estimate: **89.2 px/s**, assuming no slippage.
- Individual crossing speeds: **77.6–93.1 px/s**; complete per-track values are in objects.csv.

The inspected small carton, large white carton and brown carton retain one ID per carton in the affected later frames. Neighboring white and brown cartons remain separate. Overlap/containment and bounded surface continuity support grouping; exposed belt gaps and long separating edges oppose it. Internal labels and barcode printing are not automatically treated as object boundaries. Duplicate face IDs can reconcile across detection gaps without changing the surviving measurement history.

Residual fragmentation is still visible on ambiguous wrapped parcels near the clip end. Missed detections, loose box extents and identity errors remain possible; **10 is an estimate, not a verified unique-parcel ground truth**. Conservative suppression avoids joining parcels solely because they are close. Pixel speeds remain perspective-dependent and are not physical metres/second.

Focused checks cover same-parcel face grouping, containment, displacement-history preservation, exposed belt gaps, separating seams between touching parcels and the actual neighboring white/brown carton case. CSV crossing records and summary are checked for agreement.
