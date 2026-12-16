import pytest

from jobhunt_mcp.jobs import JobStore


def test_add_and_get_posting(jobs):
    posting = jobs.add_posting("Acme", "ML Intern", deadline="2027-01-15", location="Toronto")
    assert posting.id == 1
    assert (posting.company, posting.role, posting.status) == ("Acme", "ML Intern", "saved")
    assert posting.deadline == "2027-01-15"
    assert posting.created_at.startswith("2026-12-16T09:00:00")
    assert jobs.get_posting(1) == posting


def test_add_posting_validates_input(jobs):
    with pytest.raises(ValueError, match="ISO date"):
        jobs.add_posting("Acme", "ML Intern", deadline="Jan 15")
    with pytest.raises(ValueError, match="status"):
        jobs.add_posting("Acme", "ML Intern", status="dreaming")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="company"):
        jobs.add_posting("  ", "ML Intern")


def test_update_posting_changes_only_given_fields(jobs, clock):
    jobs.add_posting("Acme", "ML Intern", location="Toronto", notes="referral from Sam")
    clock.advance(days=1)
    updated = jobs.update_posting(1, status="applied", deadline="2027-02-01")
    assert updated.status == "applied"
    assert updated.deadline == "2027-02-01"
    assert updated.location == "Toronto"
    assert updated.notes == "referral from Sam"
    assert updated.updated_at.startswith("2026-12-17")
    assert updated.created_at.startswith("2026-12-16")


def test_update_missing_posting_raises(jobs):
    with pytest.raises(ValueError, match="No posting with id 9"):
        jobs.update_posting(9, status="applied")


def test_list_and_search_postings(jobs):
    jobs.add_posting("Acme", "ML Intern", location="Toronto")
    jobs.add_posting("Globex", "Data Intern", status="applied", notes="uses Ray")
    jobs.add_posting("Initech", "Backend Intern", status="applied")
    assert [p.company for p in jobs.list_postings()] == ["Acme", "Globex", "Initech"]
    assert [p.company for p in jobs.list_postings(status="applied")] == ["Globex", "Initech"]
    assert [p.company for p in jobs.list_postings(company="glob")] == ["Globex"]
    assert [p.company for p in jobs.search_postings("toronto")] == ["Acme"]
    assert [p.company for p in jobs.search_postings("ray")] == ["Globex"]
    assert jobs.search_postings("nothing here") == []


def test_upcoming_deadlines_window_and_status(jobs):
    jobs.add_posting("Today", "r", deadline="2026-12-16")
    jobs.add_posting("Soon", "r", deadline="2026-12-25")
    jobs.add_posting("Far", "r", deadline="2027-03-01")
    jobs.add_posting("Past", "r", deadline="2026-12-01")
    jobs.add_posting("Rejected", "r", deadline="2026-12-20", status="rejected")
    jobs.add_posting("NoDeadline", "r")
    assert [p.company for p in jobs.upcoming_deadlines(14)] == ["Today", "Soon"]
    assert [p.company for p in jobs.upcoming_deadlines(120)] == ["Today", "Soon", "Far"]


def test_contacts_crud(jobs):
    contact = jobs.add_contact("Priya Nair", "Acme", how_met="career fair", last_contact="2026-12-01")
    assert contact.id == 1
    updated = jobs.update_contact(1, last_contact="2026-12-15", notes="sent thank-you")
    assert updated.last_contact == "2026-12-15"
    assert updated.how_met == "career fair"
    jobs.add_contact("Sam Lee", "Globex")
    assert [c.name for c in jobs.list_contacts()] == ["Priya Nair", "Sam Lee"]
    assert [c.name for c in jobs.list_contacts("acme")] == ["Priya Nair"]
    with pytest.raises(ValueError, match="No contact"):
        jobs.get_contact(99)
    with pytest.raises(ValueError, match="ISO date"):
        jobs.update_contact(1, last_contact="yesterday")


def test_data_persists_across_connections(tmp_path, clock):
    from jobhunt_mcp.db import connect

    path = tmp_path / "nested" / "jobs.db"
    JobStore(connect(path), clock).add_posting("Acme", "ML Intern")
    assert [p.company for p in JobStore(connect(path), clock).list_postings()] == ["Acme"]
