from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from playwright.async_api import Browser, BrowserContext, Locator, Page, async_playwright


TARGET_URL = "https://mathbridge-ai-user-testing-kxnpfqdx5vvzhyzuvhrnmw.streamlit.app/"
CHAT_PLACEHOLDER = "Type your answer or question here..."
OUTPUT_DIR = Path("mathbridge_load_results")
DIAGNOSTIC_DIR = OUTPUT_DIR / "diagnostics"

QUESTIONS = [
    "What is the ratio of 3 red balls to 5 blue balls? Please guide me.",
    "A car travels 180 miles in 3 hours. What is the unit rate?",
    "Can you explain what 3/8 means using a fraction model?",
    "Solve 4x = 28, but guide me instead of just giving the answer.",
    "A triangle has base 10 cm and height 6 cm. How should I find its area?",
    "What is 7/12 + 2/12? Help me understand why.",
    "A recipe uses 2 cups of flour for every 3 cups of milk. What ratio describes flour to milk?",
    "If 5 notebooks cost $15, what is the cost per notebook?",
    "What does 356 divided by 13 mean in a grouping situation?",
    "Can you explain the difference between radius and diameter?",
    "A class has 12 girls and 8 boys. What is the ratio of girls to all students?",
    "How can I compare 0.75 and 3/4?",
    "If y + 9 = 17, how should I start solving for y?",
    "A rectangle is 9 units long and 4 units wide. How do I reason about its area?",
    "What is 5/6 minus 1/3? Please show me a useful first step.",
    "A runner goes 24 miles in 4 hours. What does miles per hour mean here?",
    "What does the point (3, -2) mean on a coordinate plane?",
    "There are 4 green tiles for every 7 yellow tiles. How should I interpret 4:7?",
    "If 6 bags hold 42 apples equally, how many apples are in each bag? Give me guidance.",
    "Why are 1/2 and 0.5 the same value?",
]

SECOND_ROUND = [
    "Can you show me a visual for this problem without giving away the answer?",
    "Give me another hint and teach me one useful idea first.",
]


@dataclass
class Account:
    username: str
    password: str


@dataclass
class Session:
    index: int
    account: Account
    context: BrowserContext
    page: Page


@dataclass
class Result:
    index: int
    username: str
    login_ok: bool = False
    login_seconds: float | None = None
    round1_ok: bool = False
    round1_seconds: float | None = None
    round2_ok: bool = False
    round2_seconds: float | None = None
    errors: list[str] = field(default_factory=list)
    console_errors: list[str] = field(default_factory=list)
    failed_requests: list[str] = field(default_factory=list)


async def save_page_diagnostic(page: Page, prefix: str) -> None:
    DIAGNOSTIC_DIR.mkdir(parents=True, exist_ok=True)

    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", prefix)

    try:
        await page.screenshot(
            path=str(DIAGNOSTIC_DIR / f"{safe}.png"),
            full_page=True,
        )
    except Exception:
        pass

    try:
        body = await page.locator("body").inner_text(timeout=5000)
    except Exception as exc:
        body = f"<could not read page body: {type(exc).__name__}: {exc}>"

    try:
        title = await page.title()
    except Exception:
        title = ""

    info = {
        "url": page.url,
        "title": title,
        "body_text": body[:12000],
    }
    (DIAGNOSTIC_DIR / f"{safe}.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


async def maybe_wake_streamlit(page: Page) -> bool:
    """Click Streamlit Community Cloud's wake-up button when present."""
    patterns = [
        re.compile(r"get this app back up", re.I),
        re.compile(r"wake.*app", re.I),
        re.compile(r"yes.*app", re.I),
    ]

    for pattern in patterns:
        try:
            button = page.get_by_role("button", name=pattern)
            if await button.count() > 0 and await button.first.is_visible():
                await button.first.click()
                return True
        except Exception:
            pass

    return False


async def _first_visible(locator: Locator) -> Locator | None:
    count = await locator.count()
    for i in range(count):
        item = locator.nth(i)
        try:
            if await item.is_visible():
                return item
        except Exception:
            pass
    return None


async def locate_login_controls(
    page: Page,
    timeout_seconds: float,
) -> tuple[Locator, Locator, Locator]:
    """Find the login controls without depending on one exact Streamlit label."""
    deadline = time.perf_counter() + timeout_seconds
    last_reload = 0.0

    while time.perf_counter() < deadline:
        await maybe_wake_streamlit(page)

        # Password is the most stable anchor across Streamlit versions.
        password = await _first_visible(page.locator('input[type="password"]'))

        # Username candidates, ordered from most semantic to most generic.
        username: Locator | None = None
        username_candidates = [
            page.get_by_label(re.compile(r"user(name)?|account", re.I)),
            page.get_by_placeholder(re.compile(r"user(name)?|account", re.I)),
            page.locator('input[type="text"]'),
            page.locator('input:not([type])'),
        ]
        for candidate in username_candidates:
            username = await _first_visible(candidate)
            if username is not None:
                break

        login_button: Locator | None = None
        button_candidates = [
            page.get_by_role(
                "button",
                name=re.compile(r"log\s*in|login|sign\s*in", re.I),
            ),
            page.locator('button[type="submit"]'),
        ]
        for candidate in button_candidates:
            login_button = await _first_visible(candidate)
            if login_button is not None:
                break

        if username is not None and password is not None and login_button is not None:
            return username, password, login_button

        # Streamlit may still be booting. Periodically reload rather than waiting
        # four minutes on one stale DOM.
        elapsed = timeout_seconds - max(0.0, deadline - time.perf_counter())
        if elapsed - last_reload >= 30:
            last_reload = elapsed
            try:
                await page.reload(wait_until="domcontentloaded", timeout=60_000)
            except Exception:
                pass

        await asyncio.sleep(2)

    await save_page_diagnostic(page, "login_form_not_found")

    try:
        inputs = await page.locator("input").count()
        buttons = await page.locator("button").count()
        title = await page.title()
    except Exception:
        inputs, buttons, title = -1, -1, ""

    raise TimeoutError(
        "MathBridge login form was not found. "
        f"url={page.url!r}, title={title!r}, inputs={inputs}, buttons={buttons}. "
        "See mathbridge_load_results/diagnostics/login_form_not_found.*"
    )


async def open_mathbridge(page: Page, timeout_seconds: float) -> None:
    # domcontentloaded is enough; Streamlit continues booting after this.
    await page.goto(
        TARGET_URL,
        wait_until="domcontentloaded",
        timeout=90_000,
    )
    await locate_login_controls(page, timeout_seconds)


def parse_accounts_from_text(body: str) -> list[Account]:
    start = body.lower().find("student logins")
    teacher_markers = [
        body.lower().find("teacher login"),
        body.lower().find("parent login"),
    ]
    valid_ends = [x for x in teacher_markers if x > start >= 0]
    end = min(valid_ends) if valid_ends else -1
    section = body[start:end] if start >= 0 and end > start else body

    patterns = [
        re.compile(
            r"Account:\s*([A-Za-z0-9_.@+-]+).*?Password:\s*([^\s]+)",
            re.I | re.S,
        ),
        re.compile(
            r"Username:\s*([A-Za-z0-9_.@+-]+).*?Password:\s*([^\s]+)",
            re.I | re.S,
        ),
        re.compile(
            r"([A-Za-z0-9_.@+-]+)\s*/\s*([A-Za-z0-9_.@#$%+\-]+)",
            re.I,
        ),
    ]

    found: list[Account] = []
    seen: set[tuple[str, str]] = set()

    for pattern in patterns:
        for match in pattern.finditer(section):
            pair = (match.group(1).strip(), match.group(2).strip())
            if pair not in seen:
                seen.add(pair)
                found.append(Account(*pair))
        if found:
            break

    return found


async def discover_accounts(
    browser: Browser,
    timeout_seconds: float,
) -> list[Account]:
    context = await browser.new_context()
    page = await context.new_page()

    try:
        await page.goto(
            TARGET_URL,
            wait_until="domcontentloaded",
            timeout=90_000,
        )

        # Do not assume an exact accessible label; only ensure the login form exists.
        await locate_login_controls(page, timeout_seconds)

        body = await page.locator("body").inner_text()
        accounts = parse_accounts_from_text(body)

        if not accounts:
            await save_page_diagnostic(page, "accounts_not_discovered")

        return accounts

    except Exception:
        await save_page_diagnostic(page, "account_discovery_failed")
        raise

    finally:
        await context.close()


async def enter_student_chat(page: Page, timeout_seconds: float) -> None:
    deadline = time.perf_counter() + timeout_seconds

    while time.perf_counter() < deadline:
        # Already on chat?
        try:
            box = page.get_by_placeholder(CHAT_PLACEHOLDER)
            if await box.count() > 0 and await box.first.is_visible():
                return
        except Exception:
            pass

        # Navigation label variants.
        nav_candidates = [
            page.get_by_text("Student Chat", exact=False),
            page.get_by_text("Student", exact=True),
            page.get_by_role("button", name=re.compile(r"student.*chat", re.I)),
        ]
        for candidate in nav_candidates:
            try:
                item = await _first_visible(candidate)
                if item is not None:
                    await item.click()
                    await asyncio.sleep(1)
            except Exception:
                pass

        await asyncio.sleep(1)

    await save_page_diagnostic(page, "student_chat_not_found")
    raise TimeoutError("Student Chat input was not found after login.")


async def login_session(
    browser: Browser,
    index: int,
    account: Account,
    timeout_seconds: float,
    result: Result,
) -> Session | None:
    context = await browser.new_context()
    page = await context.new_page()

    page.on(
        "console",
        lambda msg: result.console_errors.append(msg.text)
        if msg.type == "error"
        else None,
    )
    page.on(
        "requestfailed",
        lambda req: result.failed_requests.append(f"{req.method} {req.url}"),
    )

    started = time.perf_counter()

    try:
        await page.goto(
            TARGET_URL,
            wait_until="domcontentloaded",
            timeout=90_000,
        )

        username, password, login_button = await locate_login_controls(
            page,
            timeout_seconds,
        )
        await username.fill(account.username)
        await password.fill(account.password)
        await login_button.click()

        await enter_student_chat(page, timeout_seconds)

        result.login_ok = True
        result.login_seconds = time.perf_counter() - started
        return Session(index=index, account=account, context=context, page=page)

    except Exception as exc:
        result.errors.append(f"login: {type(exc).__name__}: {exc}")
        try:
            await save_page_diagnostic(page, f"user_{index+1:02d}_login_failed")
        except Exception:
            pass
        try:
            await context.close()
        except Exception:
            pass
        return None


async def chat_count(page: Page) -> int:
    return await page.locator('[data-testid="stChatMessage"]').count()


async def send_and_wait(
    page: Page,
    text: str,
    timeout_seconds: float,
) -> float:
    box = page.get_by_placeholder(CHAT_PLACEHOLDER)
    await box.wait_for(state="visible", timeout=int(timeout_seconds * 1000))

    before = await chat_count(page)
    await box.fill(text)

    started = time.perf_counter()
    await box.press("Enter")

    deadline = started + timeout_seconds
    while time.perf_counter() < deadline:
        if await chat_count(page) >= before + 2:
            return time.perf_counter() - started
        await asyncio.sleep(0.5)

    raise TimeoutError(
        f"No completed assistant reply after {timeout_seconds:.0f}s."
    )


async def run_round(
    sessions: list[Session],
    results: list[Result],
    round_number: int,
    timeout_seconds: float,
) -> None:
    async def one(session: Session) -> None:
        result = results[session.index]
        text = (
            QUESTIONS[session.index % len(QUESTIONS)]
            if round_number == 1
            else SECOND_ROUND[session.index % len(SECOND_ROUND)]
        )

        try:
            seconds = await send_and_wait(
                session.page,
                text,
                timeout_seconds,
            )
            if round_number == 1:
                result.round1_ok = True
                result.round1_seconds = seconds
            else:
                result.round2_ok = True
                result.round2_seconds = seconds

        except Exception as exc:
            result.errors.append(
                f"round{round_number}: {type(exc).__name__}: {exc}"
            )
            try:
                await save_page_diagnostic(
                    session.page,
                    f"user_{session.index+1:02d}_round{round_number}_failed",
                )
            except Exception:
                pass

    await asyncio.gather(*(one(session) for session in sessions))


def time_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "median": None, "max": None}
    return {
        "min": round(min(values), 2),
        "median": round(statistics.median(values), 2),
        "max": round(max(values), 2),
    }


def make_summary(
    results: list[Result],
    *,
    requested_users: int,
    discovered_accounts: int,
    fatal_error: str = "",
) -> dict[str, Any]:
    return {
        "requested_users": requested_users,
        "discovered_student_accounts": discovered_accounts,
        "login_success": sum(r.login_ok for r in results),
        "round1_success": sum(r.round1_ok for r in results),
        "round2_success": sum(r.round2_ok for r in results),
        "users_with_errors": sum(bool(r.errors) for r in results),
        "fatal_error": fatal_error,
        "login_seconds": time_stats(
            [r.login_seconds for r in results if r.login_seconds is not None]
        ),
        "round1_seconds": time_stats(
            [r.round1_seconds for r in results if r.round1_seconds is not None]
        ),
        "round2_seconds": time_stats(
            [r.round2_seconds for r in results if r.round2_seconds is not None]
        ),
        "console_error_count": sum(len(r.console_errors) for r in results),
        "failed_request_count": sum(len(r.failed_requests) for r in results),
    }


def write_results(
    results: list[Result],
    *,
    requested_users: int,
    discovered_accounts: int,
    fatal_error: str = "",
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = make_summary(
        results,
        requested_users=requested_users,
        discovered_accounts=discovered_accounts,
        fatal_error=fatal_error,
    )

    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (OUTPUT_DIR / "results.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with (OUTPUT_DIR / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "user",
            "username",
            "login_ok",
            "login_seconds",
            "round1_ok",
            "round1_seconds",
            "round2_ok",
            "round2_seconds",
            "errors",
            "console_errors",
            "failed_requests",
        ])
        for r in results:
            writer.writerow([
                r.index + 1,
                r.username,
                r.login_ok,
                r.login_seconds,
                r.round1_ok,
                r.round1_seconds,
                r.round2_ok,
                r.round2_seconds,
                " | ".join(r.errors),
                len(r.console_errors),
                len(r.failed_requests),
            ])


async def main_async(args: argparse.Namespace) -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results: list[Result] = []
    discovered_count = 0

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)

            try:
                accounts = await discover_accounts(browser, args.startup_timeout)
                discovered_count = len(accounts)
                print(f"Student accounts discovered: {discovered_count}")

                if not accounts:
                    fatal = (
                        "Login form loaded, but no Student credentials could be "
                        "parsed from the testing page."
                    )
                    print("ERROR:", fatal)
                    write_results(
                        results,
                        requested_users=args.users,
                        discovered_accounts=discovered_count,
                        fatal_error=fatal,
                    )
                    return 2

                if len(accounts) < args.users and not args.allow_reuse:
                    fatal = (
                        f"Requested {args.users} users but only "
                        f"{len(accounts)} unique Student accounts were discovered."
                    )
                    print("ERROR:", fatal)
                    write_results(
                        results,
                        requested_users=args.users,
                        discovered_accounts=discovered_count,
                        fatal_error=fatal,
                    )
                    return 3

                selected = [
                    accounts[i % len(accounts)]
                    for i in range(args.users)
                ]
                results = [
                    Result(index=i, username=selected[i].username)
                    for i in range(args.users)
                ]

                print(f"Opening {args.users} independent Streamlit browser sessions...")

                login_outcomes = await asyncio.gather(*[
                    login_session(
                        browser,
                        i,
                        selected[i],
                        args.startup_timeout,
                        results[i],
                    )
                    for i in range(args.users)
                ])

                sessions = [x for x in login_outcomes if x is not None]

                print(
                    f"Logged in: {len(sessions)}/{args.users}. "
                    "Starting simultaneous question burst."
                )

                if sessions:
                    await run_round(
                        sessions,
                        results,
                        round_number=1,
                        timeout_seconds=args.response_timeout,
                    )

                    print(
                        "Round 1 finished. "
                        "Starting simultaneous Hint/Visual burst."
                    )

                    await run_round(
                        sessions,
                        results,
                        round_number=2,
                        timeout_seconds=args.response_timeout,
                    )

                for session in sessions:
                    try:
                        await session.context.close()
                    except Exception:
                        pass

                write_results(
                    results,
                    requested_users=args.users,
                    discovered_accounts=discovered_count,
                )

                summary = make_summary(
                    results,
                    requested_users=args.users,
                    discovered_accounts=discovered_count,
                )
                print("\n=== RESULT ===")
                print(json.dumps(summary, indent=2))

                return 0 if (
                    summary["login_success"] == args.users
                    and summary["round1_success"] == args.users
                    and summary["round2_success"] == args.users
                ) else 1

            finally:
                await browser.close()

    except Exception as exc:
        fatal = f"{type(exc).__name__}: {exc}"
        print("FATAL TEST ERROR:", fatal)
        write_results(
            results,
            requested_users=args.users,
            discovered_accounts=discovered_count,
            fatal_error=fatal,
        )
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=20)
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=120,
        help="Seconds allowed for Streamlit startup/login UI.",
    )
    parser.add_argument(
        "--response-timeout",
        type=float,
        default=300,
        help="Seconds allowed for each chat round.",
    )
    parser.add_argument("--allow-reuse", action="store_true")
    return parser


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(build_parser().parse_args())))
