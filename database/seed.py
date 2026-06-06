import logging
import psycopg2
from config import settings
from ingestion.loader import DocumentLoader, Document
from ingestion.chunker import DocumentChunker
from ingestion.embedder import Embedder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Realistic, high-quality documentation for Nexora (each doc is >300 words)
SEED_DOCUMENTS = [
    {
        "doc_id": "doc_001",
        "title": "Getting Started with Nexora",
        "content": (
            "Welcome to Nexora, the next-generation B2B project management platform designed to help teams collaborate, "
            "track progress, and ship high-quality products faster. When you log in for the first time, you will be "
            "directed to the Nexora Command Dashboard. This dashboard is your centralized control panel, displaying "
            "an overview of your active tasks, recent project updates, upcoming deadlines, and team activity feeds. "
            "To begin using Nexora, you need to create your first workspace. A workspace represents a separate "
            "organization, department, or client folder where related projects reside. Click on the 'Create Workspace' "
            "button in the left sidebar, enter a name (such as 'Product Development' or 'Marketing Campaigns'), and select "
            "a workspace theme. Once your workspace is ready, you can start adding projects. Projects live inside "
            "workspaces and organize specific goals. Create a project by clicking the '+' icon, and choose from one "
            "of our pre-built project boards (like Kanban, Gantt, or List views). Task management is at the core of "
            "Nexora. To create a task, click 'Add Task' in any project view. Enter a clear task title, write a detailed "
            "description, choose a priority level (Low, Medium, High, or Urgent), assign it to one or more team members, "
            "and set a strict due date. You can track task progression using statuses: 'To Do', 'In Progress', 'In Review', "
            "and 'Done'. As team members work on tasks, they can post comments, attach files, and link related tasks. "
            "We recommend configuring your personal profile settings next. Click your avatar in the bottom-left corner to "
            "upload an avatar image, choose your default interface theme (including a sleek dark mode), and adjust "
            "your timezone so deadlines are aligned. For further assistance, utilize our keyboard shortcuts (press '?' "
            "anywhere on the screen) or reach out to our dedicated 24/7 global support team via the help icon. Welcome aboard!"
        ),
        "source_url": "https://docs.nexora.com/onboarding/getting-started",
        "metadata": {"category": "onboarding"}
    },
    {
        "doc_id": "doc_002",
        "title": "Managing Team Members and Permissions",
        "content": (
            "Managing team members, user roles, and security access controls in Nexora is essential for maintaining "
            "data privacy and workflow efficiency. To invite new users to your workspace, navigate to the 'Workspace Settings' "
            "menu and select the 'Members' tab. Click the 'Invite Member' button in the top-right corner. You can invite "
            "users by entering their corporate email addresses or by generating an invitation link that can be shared "
            "privately. Nexora supports four distinct user roles, each with different access levels: Workspace Administrator, "
            "Regular Member, Viewer, and Guest. Admin users have full control over the workspace settings, billing accounts, "
            "integrations, and member management. Regular Members can create workspaces, add projects, assign tasks, and "
            "upload files, but cannot modify core system configurations. Viewers have read-only access to projects and "
            "tasks; they can comment on tasks and view documents but cannot make structural changes. Guests are external "
            "collaborators (like contractors or clients) who are restricted to specific projects and cannot see the broader "
            "workspace. You can customize permissions at the project level by going to 'Project Settings' and overriding "
            "the workspace default roles. This allows you to make certain projects private to select team members even if "
            "they are administrators. If a team member leaves your organization, you should immediately deprovision their "
            "account to secure corporate data. Click the 'Remove' button next to their name in the Members list. All of their "
            "completed tasks and comments will remain intact to preserve project history, but their access will be revoked "
            "instantly. We recommend periodically auditing your workspace members and role assignments to ensure compliance "
            "with security policies. Remember, team roles are workspace-wide, but permissions can be fine-tuned per project."
        ),
        "source_url": "https://docs.nexora.com/admin/member-permissions",
        "metadata": {"category": "admin"}
    },
    {
        "doc_id": "doc_003",
        "title": "Billing and Subscription Plans",
        "content": (
            "Nexora offers flexible pricing tiers designed to scale with your team's size and complexity. Our plan structure "
            "includes Free, Professional, and Enterprise levels. The Professional plan is charged per user seat on either "
            "a monthly or discounted annual cycle. Payment is processed securely via Stripe. We accept all major credit cards, "
            "including Visa, Mastercard, American Express, and Discover. For larger teams, Enterprise plans support invoicing "
            "via bank transfer or ACH. You can update your payment details, view upcoming charges, and download historical "
            "invoices by navigating to 'Workspace Settings' and selecting the 'Billing' tab. If you need to add user seats "
            "mid-cycle, Nexora will apply a pro-rated charge to your registered payment method for the remainder of the billing "
            "period. Conversely, if you remove seats, a pro-rated credit will be applied to your next statement. To cancel your "
            "subscription, click 'Cancel Plan' at the bottom of the Billing dashboard. Your subscription will remain active "
            "until the end of your current billing period, after which your workspace will automatically downgrade to the Free "
            "tier. Downgrading to the Free plan may freeze access to certain premium boards, files, and integrations. Nexora "
            "provides a 14-day refund policy for annual subscriptions. If you are unsatisfied, contact billing@nexora.com within "
            "14 days of purchase to request a refund. Refunds are not issued for monthly subscriptions. All prices exclude VAT "
            "or local sales tax, which will be calculated based on your corporate address and displayed during checkout. "
            "If you experience payment failures (e.g. expired cards), Nexora will attempt retries 3 times over a 7-day period. "
            "If payment is not settled within 7 days, your workspace access will be temporarily suspended until resolved."
        ),
        "source_url": "https://docs.nexora.com/billing/subscription-plans",
        "metadata": {"category": "billing"}
    },
    {
        "doc_id": "doc_004",
        "title": "Integrations: Slack, GitHub, and Jira",
        "content": (
            "Connecting Nexora to your team's favorite tools helps streamline workflows and keep status updates synchronized. "
            "You can manage your connections from the 'Integrations' tab in the Workspace Settings panel. To connect Slack, "
            "click 'Install Slack App'. You will be redirected to OAuth authorization. Once authorized, you can select "
            "which Slack channels receive real-time notifications for Nexora updates, such as task creation, status changes, "
            "or comment mentions. You can also create tasks directly from Slack messages using the /nexora-create command. "
            "For software engineering teams, the GitHub integration links source code changes directly to task cards. Click "
            "'Connect GitHub' and select the repositories you wish to link. Once connected, developers can use commit messages "
            "or pull request descriptions to automate tasks. For example, typing 'fixes NEX-102' in a GitHub PR description "
            "will automatically transition the corresponding Nexora task 'NEX-102' to the 'Done' column when the PR is merged. "
            "Additionally, the Jira integration is designed for hybrid teams. It syncs issues between Nexora projects and "
            "Jira boards, enabling product managers to work in Nexora while engineering stays in Jira. You can set up "
            "uni-directional or bi-directional synchronization. Event synchronization runs automatically in the background "
            "via secure webhooks. If you encounter integration errors, check the connection status indicator. Often, "
            "expired OAuth tokens are the cause of sync failures; simply click 'Reconnect' next to the integration to refresh "
            "credentials. Ensure you have administrator rights in Slack, GitHub, and Jira before attempting connection setup."
        ),
        "source_url": "https://docs.nexora.com/integrations/third-party",
        "metadata": {"category": "integrations"}
    },
    {
        "doc_id": "doc_005",
        "title": "Project Templates and Workflows",
        "content": (
            "Standardizing processes across your organization is straightforward with Nexora's Project Templates and Custom Workflows. "
            "Templates allow you to save a project structure—including tasks, descriptions, milestones, checklists, and assignees—so "
            "you can reuse it for recurring processes. To save a project as a template, click the three dots menu at the top of "
            "the project board and select 'Save as Template'. You can make templates available workspace-wide or restrict them to "
            "specific departments. When creating a new project, you can select from your custom templates or choose from our "
            "library of built-in industry templates (such as 'Software Release', 'Employee Onboarding', or 'Marketing Launch'). "
            "Workflows define the progression of tasks. While Nexora defaults to a simple 'To Do', 'In Progress', 'Done' structure, "
            "teams can design customized workflows. Navigate to 'Project Settings' and open the 'Workflow Editor'. Here, you "
            "can define custom task statuses (such as 'QA Testing' or 'Design Review') and set strict transition rules. "
            "For example, you can enforce a rule stating that a task cannot transition directly from 'To Do' to 'Done' without "
            "passing through 'QA Testing'. You can also configure automatic assignees for specific states, ensuring that when "
            "a task moves to 'Design Review', it is automatically assigned to your lead designer. Custom workflows support "
            "board views (Kanban style columns), list views, and Gantt timeline charts. Organizing templates and workflows "
            "saves hours of setup time and maintains consistent execution standards across teams of any size."
        ),
        "source_url": "https://docs.nexora.com/workflows/templates-workflows",
        "metadata": {"category": "workflows"}
    },
    {
        "doc_id": "doc_006",
        "title": "Notifications and Alert Settings",
        "content": (
            "Staying informed about project updates without being overwhelmed by noise is critical, and Nexora's notification engine "
            "provides fine-grained control over your alert preferences. To customize your settings, click your avatar and select "
            "'Notification Preferences'. Nexora delivers alerts through four primary channels: email notifications, in-app badges, "
            "browser push notifications, and Slack messages. Email notifications summarize your unread alerts and can be configured "
            "as real-time sends, daily digests, or weekly summaries. In-app notifications appear on the bell icon in the header "
            "and flag direct mentions, task assignments, and overdue items. Browser push notifications provide real-time alerts "
            "while working in other tabs; you must grant browser permissions in your system settings to enable this. Slack notifications "
            "rely on the Slack integration (see doc_004). You can customize alerts by activity type. For instance, you can choose "
            "to receive emails only when you are assigned a task or mentioned in a comment, while turning off emails for general "
            "status updates in projects you watch. If you find yourself receiving too many emails, we suggest choosing the "
            "'Daily Digest' option, which delivers a clean summary of activity at 8:00 AM your local time. For urgent alerts, "
            "such as when a project deadline is updated or a high-priority task is blocked, Nexora overrides general quiet hours "
            "to ensure critical updates reach you. Adjusting your notification matrix prevents alert fatigue and helps you focus "
            "on high-priority work."
        ),
        "source_url": "https://docs.nexora.com/user/notifications-settings",
        "metadata": {"category": "user-settings"}
    },
    {
        "doc_id": "doc_007",
        "title": "Data Export and Backup",
        "content": (
            "At Nexora, we believe you should always have full ownership of your data, which is why we provide robust export "
            "and backup capabilities. Workspace Administrators can export all workspace data by visiting 'Workspace Settings' "
            "and selecting the 'Data Management' tab. You can export project files, tasks, user comments, custom fields, and "
            "activity logs. Export formats include CSV for spreadsheets, JSON for custom database ingestion, and formatted PDF "
            "for executive summaries. Depending on the size of your workspace, generating an export can take anywhere from a "
            "few minutes to several hours. Once ready, Nexora will send a secure download link to your registered email. "
            "For security reasons, this link will expire 24 hours after generation. Enterprise plan subscribers can configure "
            "automated backups. Automated backups can be scheduled daily, weekly, or monthly, and stored in our secure AWS S3 "
            "buckets or directly transferred to your organization's own cloud storage (S3, Azure Blob, or Google Cloud Storage) "
            "via custom API keys. In addition to exports, you can archive individual projects that are no longer active. "
            "Archiving removes the project from active dashboards and sidebars, but preserves all data for compliance and "
            "reporting, allowing you to restore it at any time. Nexora's data retention policy ensures that if you cancel your "
            "subscription or delete your account, your data is retained for 30 days in our backups before being permanently "
            "purged from all production and backup servers, in compliance with GDPR and CCPA regulations."
        ),
        "source_url": "https://docs.nexora.com/security/export-backup",
        "metadata": {"category": "security"}
    },
    {
        "doc_id": "doc_008",
        "title": "Two-Factor Authentication Setup",
        "content": (
            "Two-Factor Authentication (2FA) is a critical security measure that adds an extra layer of protection to your "
            "Nexora account. By requiring two forms of identification—your password and a temporary verification code—2FA prevents "
            "unauthorized access even if your password is compromised. To enable 2FA, navigate to your 'Account Settings' and "
            "click on the 'Security' tab. In the Two-Factor Authentication section, click 'Enable 2FA'. You will be prompted "
            "to re-enter your password to verify your identity. Once verified, Nexora will display a unique QR code on the screen. "
            "Use a mobile authenticator app (such as Google Authenticator, Duo Mobile, Microsoft Authenticator, or 1Password) to "
            "scan the QR code. The app will generate a six-digit verification code that changes every 30 seconds. Enter the current "
            "six-digit code into Nexora to complete the setup. Once enabled, Nexora will generate 10 single-use recovery codes. "
            "Download or print these recovery codes and store them in a secure place. If you lose access to your phone or "
            "authenticator app, these recovery codes are the only way to log back into your account. If you lose your recovery "
            "codes and your phone, you must contact corporate administration to manually reset your account access. "
            "Administrators can mandate 2FA workspace-wide, forcing all members to configure 2FA before they can access projects. "
            "To enforce 2FA, toggle 'Enforce 2FA for all members' in Workspace Settings. Users will be given a 3-day grace period "
            "to set up their 2FA, after which they will be locked out until configuration is completed."
        ),
        "source_url": "https://docs.nexora.com/security/2fa-setup",
        "metadata": {"category": "security"}
    },
    {
        "doc_id": "doc_009",
        "title": "API Access and Webhooks",
        "content": (
            "Nexora provides developers with powerful REST APIs and Webhook capabilities to build custom tools, automate "
            "internal reporting, and sync data with external systems. To start building, you need to generate an API key. "
            "Navigate to your personal 'Account Settings', click the 'Developer Portal' tab, and select 'Generate API Token'. "
            "Give your token a descriptive name and choose its scope (Read, Write, or Admin). Copy the token immediately; "
            "for security reasons, Nexora will never show the token code again. Treat this token as a password—anyone with access "
            "to it can access your project data. The API is rate-limited to 600 requests per minute per token to ensure system stability. "
            "Webhooks let you register a destination URL that Nexora will send HTTP POST payloads to in real time whenever events "
            "occur. Supported webhook events include task.created, task.updated, task.deleted, and comment.added. To configure a webhook, "
            "go to 'Workspace Settings', open the 'Webhooks' panel, click 'Add Webhook', and enter your endpoint URL. "
            "Nexora will sign every webhook payload using a secret key, which you can use to verify that the request originated "
            "from us. If your server returns a non-2xx status code, Nexora will retry delivery using an exponential backoff schedule "
            "over a 24-hour period. If a webhook fails consistently for 7 days, it will be automatically deactivated. You can "
            "monitor delivery logs, inspect headers, and trigger test payloads from the developer dashboard."
        ),
        "source_url": "https://docs.nexora.com/developer/api-webhooks",
        "metadata": {"category": "developer"}
    },
    {
        "doc_id": "doc_010",
        "title": "Troubleshooting Common Errors",
        "content": (
            "While Nexora strives to provide a seamless, bug-free project management experience, you may occasionally run into "
            "unexpected behaviors or common errors. This troubleshooting guide covers the most frequent issues and how to resolve them. "
            "If you experience loading failures, slow performance, or visual glitching, the primary cause is typically local browser "
            "cache build-up. We recommend performing a hard refresh (Ctrl + F5 on Windows or Cmd + Shift + R on Mac) or clearing "
            "your browser cache and cookies. Nexora officially supports the latest versions of Google Chrome, Mozilla Firefox, "
            "Apple Safari, and Microsoft Edge. If you are using third-party browser extensions (especially ad blockers or script "
            "blockers), try disabling them as they can interfere with our real-time WebSockets connection. Another common error "
            "is the 'ERR_502: Bad Gateway' or 'Failed to synchronize task data' warning. This occurs when local offline changes "
            "conflict with server-side updates, or during brief periods of database replication latency. Usually, waiting 30 seconds "
            "and retrying the operation will resolve the issue. If you receive an 'Upload Limit Exceeded' message while attaching files, "
            "please note that individual file attachments are capped at 50MB on Professional plans and 250MB on Enterprise plans. "
            "For larger files, we recommend linking to external cloud storage providers (such as Google Drive or Dropbox) inside the "
            "task description. Finally, if Slack or GitHub updates are not syncing to your boards, navigate to the Integrations panel "
            "to check if your authorization token has expired, and click 'Reconnect' if necessary. For critical system outages, "
            "always check our public status page at status.nexora.com."
        ),
        "source_url": "https://docs.nexora.com/help/troubleshooting",
        "metadata": {"category": "help"}
    }
]

def seed_db(conn):
    logger.info("Initializing schema setup...")
    with conn.cursor() as cur:
        # Run migrations
        with open("database/migrations/001_initial.sql", "r") as f:
            migration_sql = f.read()
        cur.execute(migration_sql)
        conn.commit()
    logger.info("Database schema migrated.")

    logger.info("Seeding documents...")
    loader = DocumentLoader()
    documents = loader.load_batch(SEED_DOCUMENTS)
    doc_count = loader.save_to_db(documents, conn)
    logger.info(f"Successfully seeded {doc_count} documents.")

    logger.info("Chunking documents...")
    chunker = DocumentChunker(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    chunks = chunker.chunk_batch(documents)
    logger.info(f"Created {len(chunks)} chunks.")

    logger.info("Generating embeddings and saving chunks...")
    embedder = Embedder()
    chunk_count = embedder.embed_and_store_chunks(chunks, conn)
    logger.info(f"Successfully stored {chunk_count} chunks with embeddings.")
    
    logger.info("Seed completed successfully.")

if __name__ == "__main__":
    conn = psycopg2.connect(settings.database_url)
    try:
        seed_db(conn)
    finally:
        conn.close()
