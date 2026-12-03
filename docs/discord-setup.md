# Talk to Shiori through Discord (optional)

This runs a separate bridge. Shiori's daemon stays on its local Unix socket.
Nothing is enabled until you install and start the bridge yourself.

1. Open the [Discord Developer Portal](https://discord.com/developers/applications),
   choose **New Application**, and give it a name (for example Shiori).
2. Open **Bot**, add a bot if the application does not already have one, then
   **Reset Token** and copy the bot token. Keep it private; do not paste it into chat.
3. Under **Bot > Privileged Gateway Intents**, enable **Message Content Intent**.
   Leave Server Members and Presence intents off.
4. Open **OAuth2 > URL Generator**. Select scopes **bot** and
   **applications.commands**. Under Bot Permissions select only **View Channels**,
   **Send Messages**, **Attach Files**, **Read Message History**, and **Add Reactions**.
   Open the generated URL and invite the bot to your personal server.
5. In Discord, open **User Settings > Advanced** and turn on **Developer Mode**.
   Right-click your own user and choose **Copy User ID**. Right-click the server
   and the channel you want to use and copy their IDs too. Only your user ID will
   be accepted. The bridge ignores all other users and all other server channels,
   including threads. DMs from you also work (allow DMs from server members if needed).
6. Photos above the lowest spice level go to your DMs by default, with a short note
   in the channel. To get them in the server channel instead, open **Edit Channel >
   Overview**, mark it **Age-Restricted Channel** and set `private_photos_in_channel`
   below. Those photos are always sent with spoiler filenames.
7. From this repository, create the config privately:

   ```sh
   mkdir -p ~/.config/shiori
   (umask 077; cp docs/discord.example.toml ~/.config/shiori/discord.toml)
   chmod 600 ~/.config/shiori/discord.toml
   ```

   Edit that file with your token and IDs:

   ```toml
   token = "YOUR_BOT_TOKEN"
   user_id = 123
   guild_id = 456
   channel_id = 789
   private_photos_in_channel = false
   ```

   Omit `guild_id` and `channel_id` for DMs only. `SHIORI_DISCORD_TOKEN` overrides
   the token in the file, but the private config file and `user_id` are still
   required. When using systemd, the environment variable must be available to
   the user service, not just your shell. With `XDG_CONFIG_HOME` set, use
   `$XDG_CONFIG_HOME/shiori/discord.toml` instead.
8. Install the optional dependency into the project's venv, then explicitly
   install and start the bridge using the same venv as the daemon:

   ```sh
   cd Shiori   # your clone
   uv pip install --python .venv/bin/python -e '.[discord]'
   .venv/bin/shiori discord-install
   systemctl --user status shiori-discord
   journalctl --user -u shiori-discord -f
   ```

   The unit wants/starts `shiori.service` and restarts the bridge on failure.
   Installing the normal daemon does not enable Discord. Missing config, missing
   token/user ID, or group/other-readable config stops startup with exit code 2.

Send text or upload files (up to 20, each at most 25 MB). Commands are typed as
ordinary message text: `/pic [0-3] description`, `/regen`, `/roleplay start name`,
`/roleplay end`, `/dnd minutes|off`, `/mood`, `/help`. These are not registered
Discord application slash commands; cancel Discord's command picker if needed.
Manage/create role-play personas in the TUI first. Replies follow your last DM
or configured channel; proactive messages and replies after 30 minutes of
inactivity go to your DMs. Welcome history is not reposted after reconnecting.
Uploaded files are cached privately under `~/.cache/shiori/discord/<message id>/`;
files older than seven days are removed on startup. The daemon may retain its
usual shared copies as it does for TUI uploads.

## Privacy and stopping

Messages and photos sent through Discord leave your PC and are stored on
Discord's servers. People who can view the chosen server channel can read its
messages and photos. The rest of Shiori stays local; the daemon itself never
connects to Discord or the internet. The bridge connects only your configured
user's DMs and the single configured server/channel to the local socket. It does
not forward other people's messages. Discord mentions are disabled in its output.

Stop it and disable automatic startup with:

```sh
systemctl --user disable --now shiori-discord
```

Shiori's local daemon and TUI continue to work. Reset the token in the Developer
Portal if it is ever exposed.

Discord API behavior follows the [discord.py API reference](https://discordpy.readthedocs.io/en/stable/api.html).
