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

from playwright.async_api import Browser, BrowserContext, Page, async_playwright


TARGET_URL = "https://mathbridge-ai-user-testing-kxnpfqdx5vvzhyzuvhrnmw.streamlit.app/"
CHAT_PLACEHOLDER = "Type your answer or question here..."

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


async def discover_accounts(browser: Browser, timeout_ms: int) -> list[Account]:
    context = await browser.new_context()
    page = await context.new_page()
    try:
        await page.goto(TARGET_URL, wait_until="domcontentloaded", timeout=timeout_ms)
        await page.get_by_label("Username", exact=True).wait_for(
            state="visible", timeout=timeout_ms
        )

        body = await page.locator("body").inner_text()

        start = body.find("Student logins")
        end = body.find("Teacher login")
        section = body[start:end] if start >= 0 and end > start else body

        patterns = [
            re.compile(
                r"Account:\s*([A-Za-z0-9_.@+-]+).*?Password:\s*([^\s]+)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"Username:\s*([A-Za-z0-9_.@+-]+).*?Password:\s*([^\s]+)",
                re.IGNORECASE | re.DOTALL,
            ),
        ]

        found: list[Account] = []
        seen: set[str] = set()
        for pattern in patterns:
            for match in pattern.finditer(section):
                username = match.group(1).strip()
                password = match.group(2).strip()
                if username not in seen:
                    seen.add(username)
                    found.append(Account(username, password))
            if found:
                break

        return found
    finally:
        await context.close()


async def enter_student_chat(page: Page, timeout_ms: int) -> None:
    try:
        tab = page.get_by_text("Student Chat", exact=True)
        await tab.wait_for(state="visible", timeout=timeout_ms)
        await tab.click()
    except Exception:
        pass

    await page.get_by_placeholder(CHAT_PLACEHOLDER).wait_for(
        state="visible", timeout=timeout_ms
    )


async def login_session(
    browser: Browser,
    index: int,
    account: Account,
    timeout_ms: int,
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
        await page.goto(TARGET_URL, wait_until="domcontentloaded", timeout=timeout_ms)

        await page.get_by_label("Username", exact=True).fill(account.username)
        await page.get_by_label("Password", exact=True).fill(account.password)
        await page.get_by_role("button", name="Log in", exact=True).click()

        await enter_student_chat(page, timeout_ms)

        result.login_ok = True
        result.login_seconds = time.perf_counter() - started
        return Session(index=index, account=account, context=context, page=page)

    except Exception as exc:
        result.errors.append(f"login: {type(exc).__name__}: {exc}")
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

        if round_number == 1:
            text = QUESTIONS[session.index % len(QUESTIONS)]
        else:
            text = SECOND_ROUND[session.index % len(SECOND_ROUND)]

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

    # asyncio.gather launches all chat submissions in the same event-loop burst.
    await asyncio.gather(*(one(session) for session in sessions))


async def capture_failures(
    sessions: list[Session],
    results: list[Result],
    folder: Path,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)

    for session in sessions:
        result = results[session.index]
        if not result.errors:
            continue

        try:
            await session.page.screenshot(
                path=str(
                    folder
                    / f"user_{result.index + 1:02d}_{result.username}.png"
                ),
                full_page=True,
            )
        except Exception:
            pass


def time_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "median": None, "max": None}

    return {
        "min": round(min(values), 2),
        "median": round(statistics.median(values), 2),
        "max": round(max(values), 2),
    }


def make_summary(results: list[Result]) -> dict[str, Any]:
    return {
        "requested_users": len(results),
        "login_success": sum(r.login_ok for r in results),
        "round1_success": sum(r.round1_ok for r in results),
        "round2_success": sum(r.round2_ok for r in results),
        "users_with_errors": sum(bool(r.errors) for r in results),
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


def write_results(results: list[Result], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)

    summary = make_summary(results)

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output / "results.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with (output / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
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
            ]
        )

        for r in results:
            writer.writerow(
                [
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
                ]
            )


async def main_async(args: argparse.Namespace) -> int:
    timeout_ms = int(args.timeout * 1000)
    output = Path("mathbridge_load_results")

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)

        accounts = await discover_accounts(browser, timeout_ms)

        print(f"Student accounts discovered: {len(accounts)}")

        if not accounts:
            print("ERROR: Could not discover any Student login credentials.")
            await browser.close()
            return 2

        if len(accounts) < args.users and not args.allow_reuse:
            print(
                f"ERROR: requested {args.users} users but only "
                f"{len(accounts)} unique Student accounts were discovered."
            )
            print(
                "Run with allow_reuse enabled for infrastructure-only load testing."
            )
            await browser.close()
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

        login_tasks = [
            login_session(
                browser,
                i,
                selected[i],
                timeout_ms,
                results[i],
            )
            for i in range(args.users)
        ]

        login_outcomes = await asyncio.gather(*login_tasks)
        sessions = [
            session
            for session in login_outcomes
            if session is not None
        ]

        print(
            f"Logged in: {len(sessions)}/{args.users}. "
            "Starting simultaneous question burst."
        )

        if sessions:
            await run_round(
                sessions=sessions,
                results=results,
                round_number=1,
                timeout_seconds=args.timeout,
            )

            print("Round 1 finished. Starting simultaneous Hint/Visual burst.")

            await run_round(
                sessions=sessions,
                results=results,
                round_number=2,
                timeout_seconds=args.timeout,
            )

            await capture_failures(
                sessions,
                results,
                output / "failure_screenshots",
            )

        for session in sessions:
            try:
                await session.context.close()
            except Exception:
                pass

        await browser.close()

    write_results(results, output)

    summary = make_summary(results)
    print("\n=== RESULT ===")
    print(json.dumps(summary, indent=2))

    full_success = (
        summary["login_success"] == args.users
        and summary["round1_success"] == args.users
        and summary["round2_success"] == args.users
    )

    return 0 if full_success else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--allow-reuse", action="store_true")
    return parser


if __name__ == "__main__":
    raise SystemExit(
        asyncio.run(main_async(build_parser().parse_args()))
    )
