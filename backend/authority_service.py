"""Suggest eligible complaint handlers from PostgreSQL authority relationships.

An authority's reporting relationship is an eligibility hint, not proof that
there is no conflict of interest. Confidential cases require admin confirmation.
"""


def load_case(cursor, complaint_id, lock=False):
    sql = """
        SELECT c.complaint_id, c.complaint_type, c.is_confidential,
               c.against_authority_id, c.assigned_authority_id, c.status,
               cat.department_id, d.default_authority_id, d.is_active
        FROM complaints c
        LEFT JOIN categories cat ON c.category_id = cat.category_id
        LEFT JOIN departments d ON cat.department_id = d.department_id
        WHERE c.complaint_id = %s
    """
    if lock:
        sql += " FOR UPDATE OF c"
    cursor.execute(sql, (complaint_id,))
    row = cursor.fetchone()
    if row is None:
        return None
    return dict(zip(("complaint_id", "complaint_type", "confidential",
                     "against_id", "assigned_id", "status", "department_id",
                     "default_id", "department_active"), row))


def load_authorities(cursor):
    cursor.execute("""
        SELECT authority_id, name, designation, department_id, reports_to, is_active
        FROM authorities
        ORDER BY authority_id
    """)
    keys = ("authority_id", "name", "designation", "department_id", "reports_to", "is_active")
    return {row[0]: dict(zip(keys, row)) for row in cursor.fetchall()}


def chain(authorities, start):
    """Follow reporting relationships, stopping on missing records or cycles."""
    seen = set()
    result = []
    while start is not None and start in authorities and start not in seen:
        seen.add(start)
        result.append(start)
        start = authorities[start]["reports_to"]
    return result


def authority_options(case, authorities, independent_ids=()):
    against = case["against_id"]
    confidential = (case["confidential"] or
                    case["complaint_type"] in ("authority_related", "authority")
                    or against is not None)
    options = []
    suggested = None

    def eligible(aid):
        authority = authorities.get(aid)
        if not authority or not authority["is_active"] or aid == against:
            return False
        # Never route a grievance to a known subordinate of the accused.
        if confidential and against in chain(authorities, aid):
            return False
        return True

    def add(aid):
        if aid not in options and eligible(aid):
            options.append(aid)

    if confidential:
        if against is None or against not in authorities:
            reason = "Missing target authority. Verify the complaint before assignment."
        else:
            chain_ids = chain(authorities, authorities[against]["reports_to"])
            for aid in chain_ids:
                add(aid)
            suggested = options[0] if options else None
            # Independently authorized reviewers may be offered for manual review.
            for aid in independent_ids:
                add(aid)
            if suggested is None:
                reason = "No eligible supervisor is configured. Review the independent options or arrange an authorized reviewer."
            else:
                reason = "Suggested from the reporting hierarchy. Confirm the reviewer has no conflict of interest."
    else:
        default_id = case["default_id"]
        department_id = case["department_id"]
        if case["department_active"] and department_id is not None:
            add(default_id)
            if default_id in options:
                suggested = default_id
            for aid, authority in authorities.items():
                if authority["department_id"] == department_id:
                    add(aid)
            for aid in chain(authorities, default_id)[1:]:
                add(aid)
            reason = ("Suggested from the department's default authority."
                      if suggested is not None else
                      "Department has no active default authority. Select an eligible handler manually.")
        else:
            reason = "No active department is mapped to this complaint. Correct its category or department before assignment."

    return {
        "suggested_authority_id": suggested,
        "reason": reason,
        "options": [
            {key: authorities[aid][key] for key in ("authority_id", "name", "designation")}
            for aid in options
        ],
        "confidential": bool(confidential),
        "current_authority_id": case["assigned_id"],
        "can_assign": case["status"].strip().lower() in ("pending", "declined"),
    }
