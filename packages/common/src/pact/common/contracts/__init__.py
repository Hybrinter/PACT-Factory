"""What all parts share: units, records, messages, configuration and device interfaces.

A time whose name ends in `_at` is in seconds since 1970-01-01 00:00 UTC, without leap seconds.
That clock may be corrected and jump. Deadlines and gimbal timing therefore use names that end in
`_at_uptime`: seconds since the computer started, which never jump and are alike in every process.
Records cannot be changed once made, and none has default values: whoever makes one decides all.
"""
