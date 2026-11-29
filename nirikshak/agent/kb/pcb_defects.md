# PCB bare-board defects

## open
Trace fully broken, circuit is open. Critical: the board cannot work. Disposition: SCRAP the board; repair by jumper wire only if the customer allows it. Likely causes: over-etching, scratch or handling damage on the panel, dry-film defect, under-exposure. Check: etchant concentration and conveyor speed, dry-film lamination for wrinkles or dirt, handling marks on the panel.

## short
Unwanted copper bridges two conductors. Critical: electrical short. Disposition: SCRAP, or REWORK by laser/knife isolation only on wide spacing. Likely causes: under-etching, photoresist residue, dust on phototool or artwork, copper residue after etching. Check: phototool and artwork cleanliness, developer and etch breakpoint, cleanroom particle count.

## mousebite
Small bite missing from a trace edge, trace still connected. Major if the conductor width loss is more than 20 percent (IPC class 2), minor below that. Disposition: REWORK is not possible on copper, so ACCEPT if within width tolerance, otherwise SCRAP. Likely causes: resist lifting at the edge, nicks in the phototool, uneven etch. Check: phototool edge nicks, resist adhesion and pre-clean, etch spray uniformity.

## spur
Small copper protrusion from a trace edge. Major when it reduces spacing to a neighbour below the minimum clearance, otherwise minor. Disposition: REWORK by trimming. Likely causes: resist defects, scratches on artwork, incomplete development. Check: artwork scratches, developer strength and time.

## copper
Spurious isolated copper island not connected to any trace. Minor if far from conductors, major if it reduces clearance. Disposition: REWORK by removal. Likely causes: copper residue, resist pinholes during plating, particles on phototool. Check: etch completeness, phototool particles.

## pin-hole
Small hole inside copper. Minor when it removes less than 20 percent of conductor width, major otherwise. Disposition: CONTINUE if small and isolated; RECHECK if three or more appear recently; major pin-holes cannot be reworked, SCRAP. Likely causes: dust or air bubbles under resist, plating pits, pin-holes in the photoresist. Check: lamination for trapped air, dust on laminator rollers, plating bath filtration.
