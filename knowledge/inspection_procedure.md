# Work instruction: visual surface inspection of steel strip

## Purpose
This example procedure describes how an automated visual inspection result is checked, graded
and reported. It is an illustration for this project, not a real plant standard.

## Inspection steps
1. The camera image is checked by the classification model, which gives the defect type.
2. The detection model marks every defect with a bounding box.
3. The system grades the severity with the rules below and writes an inspection report.
4. An inspector confirms every report graded "major" before the coil is released.

## Severity rules
- **None**: no defect detected with a confidence of at least 0.25.
- **Minor**: defects cover less than 10 percent of the inspected image area.
- **Major**: defects cover 10 percent or more of the image area, or there are more than five
  separate defects in one image (a cluster).
- If the classification confidence is below 0.6, the result is marked "needs review" and an
  inspector must check it, whatever the severity.

## Escalation
- Major defects on three coils in a row: stop and inform the shift leader.
- Any repeated defect at the same width position: inform maintenance, because one machine part
  (nozzle, guide, roller) is the likely cause.

## Report content
Each report contains the defect type and confidence, the number of detected defects, the
affected area, the severity, the likely causes and corrective actions from the defect
catalogue, and the sources used.
